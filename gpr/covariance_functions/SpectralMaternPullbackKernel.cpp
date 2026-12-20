// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "SpectralMaternPullbackKernel.h"

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <deque>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "RgdescPullbackChart.h"

namespace gpr {

namespace {

using ExtendedVector = Eigen::Matrix<long double, Eigen::Dynamic, 1>;

// Exact machine-precision threshold (no ad-hoc tolerances).
constexpr double kMachEps = std::numeric_limits<double>::epsilon();

// Exact Bochner-Matern smoothness orders nu and radial scale factors 2 * nu.
constexpr double kMatern52Nu = 5.0 / 2.0;
constexpr double kMatern72Nu = 7.0 / 2.0;
constexpr double kMatern52ScaleFactor = 5.0;  // 2 * nu for nu = 5/2
constexpr double kMatern72ScaleFactor = 7.0;  // 2 * nu for nu = 7/2

// Exact local gradient metric coefficients c_nu = -2 * rho'_nu(0) / sf2:
//   c_{5/2} = 5 / 3,  c_{7/2} = 7 / 5.
constexpr double kMatern52MetricCoeff = 5.0 / 3.0;
constexpr double kMatern72MetricCoeff = 7.0 / 5.0;

// Exact Matern-5/2 radial jet coefficients for q = ||delta||^2 / l^2 and
// r = sqrt(5 * q):
//   rho(q)        = sf2 * (1 + r + (1 / 3) * r^2) * exp(-r)
//   rho'(q)       = -(5 / 6) * sf2 * (1 + r) * exp(-r)
//   rho''(q)      =  (25 / 12) * sf2 * exp(-r)
//   rho'''(q)     = -(125 / 24) * sf2 * exp(-r) / r  (for r > sqrt(eps))
//   q * rho'''(q) = -(25 / 24) * sf2 * r * exp(-r)
constexpr double kMatern52QuadCoeff = 1.0 / 3.0;
constexpr double kMatern52D1Coeff = -5.0 / 6.0;
constexpr double kMatern52D2Coeff = 25.0 / 12.0;
constexpr double kMatern52D3Coeff = -125.0 / 24.0;
constexpr double kMatern52QD3Coeff = -25.0 / 24.0;

// Exact Matern-7/2 radial jet coefficients for q = ||delta||^2 / l^2 and
// r = sqrt(7 * q):
//   rho(q)        = sf2 * (1 + r + (2 / 5) * r^2 + (1 / 15) * r^3) * exp(-r)
//   rho'(q)       = -(7 / 30) * sf2 * (3 + 3 * r + r^2) * exp(-r)
//   rho''(q)      =  (49 / 60) * sf2 * (1 + r) * exp(-r)
//   rho'''(q)     = -(343 / 120) * sf2 * exp(-r)  (globally finite & C^3 at
//   q=0) q * rho'''(q) = -(49 / 120) * sf2 * r^2 * exp(-r)
constexpr double kMatern72QuadCoeff = 2.0 / 5.0;
constexpr double kMatern72CubicCoeff = 1.0 / 15.0;
constexpr double kMatern72D1Coeff = -7.0 / 30.0;
constexpr double kMatern72D2Coeff = 49.0 / 60.0;
constexpr double kMatern72D3Coeff = -343.0 / 120.0;
constexpr double kMatern72QD3Coeff = -49.0 / 120.0;

struct RadialJetsLD {
    long double value = 0.0L;
    long double d1 = 0.0L;
    long double d2 = 0.0L;
    long double d3 = 0.0L;
};

// Extended-precision radial jets with exact rational coefficients.
RadialJetsLD evaluateRadialLD(
    long double q, long double variance,
    SpectralMaternPullbackKernel::Smoothness smoothness)
{
    const long double q_clamped = std::max(0.0L, q);
    if (smoothness == SpectralMaternPullbackKernel::Smoothness::Matern52) {
        if (q_clamped == 0.0L) {
            return RadialJetsLD{
                variance,
                (-5.0L / 6.0L) * variance,
                (25.0L / 12.0L) * variance,
                0.0L,
            };
        }
        const long double r = std::sqrt(5.0L * q_clamped);
        const long double e = std::exp(-r);
        // Matern-5/2 is C^2 at r = 0 with a 1/r integrable cusp in rho'''(q).
        // Guard r <= sqrt(eps_double) cleanly as 0 so training-point queries
        // never emit NaN/Inf while the omitted O(r^2) term is O(eps).
        const long double r_guard =
            std::sqrt(static_cast<long double>(kMachEps));
        const long double d3 =
            (r > r_guard) ? ((-125.0L / 24.0L) * variance * e / r) : 0.0L;
        return RadialJetsLD{
            variance * (1.0L + r + (1.0L / 3.0L) * r * r) * e,
            (-5.0L / 6.0L) * variance * (1.0L + r) * e,
            (25.0L / 12.0L) * variance * e,
            d3,
        };
    }
    // Smoothness::Matern72 (nu = 7/2, globally C^3 smooth even at q = 0).
    if (q_clamped == 0.0L) {
        return RadialJetsLD{
            variance,
            (-7.0L / 10.0L) * variance,
            (49.0L / 60.0L) * variance,
            (-343.0L / 120.0L) * variance,
        };
    }
    const long double r = std::sqrt(7.0L * q_clamped);
    const long double r2 = r * r;
    const long double e = std::exp(-r);
    return RadialJetsLD{
        variance * (1.0L + r + (2.0L / 5.0L) * r2 + (1.0L / 15.0L) * r2 * r) *
            e,
        (-7.0L / 30.0L) * variance * (3.0L + 3.0L * r + r2) * e,
        (49.0L / 60.0L) * variance * (1.0L + r) * e,
        (-343.0L / 120.0L) * variance * e,
    };
}

struct PullbackTrainingSite {
    Eigen::VectorXd cartesian;
    Eigen::VectorXd scaled_coords;  ///< z_j = Phi(x_j) / s
    ExtendedVector chart_u;         ///< u_j = J_z(x_j) * w_{G,j}
    ExtendedVector cart_wg;         ///< w_{G,j} in R^d
    long double weight_e = 0.0L;
};

struct QuerySiteJet {
    ExtendedVector delta;
    ExtendedVector u;
    long double a2 = 0.0L;
    long double s1 = 0.0L;
    long double s2 = 0.0L;
};

constexpr double kGradientSign = 1.0;
constexpr double kForceSign = -1.0;

constexpr double metricCoefficient(
    SpectralMaternPullbackKernel::Smoothness smoothness) noexcept
{
    return (smoothness == SpectralMaternPullbackKernel::Smoothness::Matern52)
               ? kMatern52MetricCoeff
               : kMatern72MetricCoeff;
}

// Standard Nocedal & Wright (2006) Algorithm 3.5 / 3.6 Armijo-Wolfe constants
// for quasi-Newton / L-BFGS line search.
constexpr double kWolfeC1 = 1.0e-4;
constexpr double kWolfeC2 = 0.9;
// Per-trial log-hyperparameter step clamp |dtheta_i| <= 5.0 derived from
// exponential dynamic-range safety (at most e^5 ~ 148x per line-search step).
constexpr double kMaxStepLog = 5.0;
// Exact dyadic 1/8 margin safeguarding cubic Hermite interpolation in zoom.
constexpr double kCubicZoomPad = 0.125;
// Binary64 mantissa width (53 bits) bounds pure-bisection depth in zoom.
constexpr int kBinary64Digits = std::numeric_limits<double>::digits;

// Analytical IEEE-754 safety bound on |log(theta)| so ell^4 and ell^{-4} stay
// strictly inside normal binary64 dynamic range with ample headroom.
double maxLogHyperparameterBound() noexcept
{
    return 0.125 * std::log(std::numeric_limits<double>::max());
}

double medianPositive(std::vector<double>& values, double fallback)
{
    if (values.empty()) {
        return fallback;
    }
    std::sort(values.begin(), values.end());
    const std::size_t count = values.size();
    const std::size_t mid = count / 2U;
    return (count % 2U == 1U) ? values[mid]
                              : (0.5 * (values[mid - 1U] + values[mid]));
}

SpectralMaternPullbackKernel::Hyperparameters dataDrivenInitialHyperparameters(
    const SpectralMaternPullbackKernel::PreparedPullbackJoint& prepared,
    const Eigen::VectorXd& targets,
    SpectralMaternPullbackKernel::Smoothness smoothness,
    const SpectralMaternPullbackKernel::Hyperparameters& fallback)
{
    SpectralMaternPullbackKernel::Hyperparameters hp = fallback;

    std::vector<double> desc_dists;
    std::vector<double> cart_dists;
    const std::size_t off_diag_cap =
        (prepared.n > 1) ? (static_cast<std::size_t>(prepared.n) *
                            static_cast<std::size_t>(prepared.n - 1) / 2U)
                         : 0U;
    desc_dists.reserve(off_diag_cap);
    cart_dists.reserve(off_diag_cap);

    double jac_trace_sum = 0.0;
    for (const auto& pair: prepared.pairs) {
        if (pair.i == pair.j) {
            jac_trace_sum += pair.jac_gram.trace();
        } else {
            if (pair.desc_dist2 > 0.0 && std::isfinite(pair.desc_dist2)) {
                desc_dists.push_back(std::sqrt(pair.desc_dist2));
            }
            if (pair.cart_dist2 > 0.0 && std::isfinite(pair.cart_dist2)) {
                cart_dists.push_back(std::sqrt(pair.cart_dist2));
            }
        }
    }

    hp.length_scale = medianPositive(desc_dists, fallback.length_scale);
    hp.residual_length_scale =
        medianPositive(cart_dists, fallback.residual_length_scale);

    const Eigen::Index n = prepared.n;
    const Eigen::Index dim = prepared.dim;
    const auto y_e = targets.head(n);
    const double energy_rms2 =
        (n > 0) ? (y_e.squaredNorm() / static_cast<double>(n)) : 0.0;
    double var_e = 0.0;
    if (n >= 2) {
        const double mean_e = y_e.mean();
        var_e =
            (y_e.array() - mean_e).square().sum() / static_cast<double>(n - 1);
    }

    const double min_normal = std::numeric_limits<double>::min();
    const double mean_round = static_cast<double>(n) * kMachEps;
    // Exact 4^2 dyadic margin above floating-point mean-subtraction variance
    // rounding floor O((n * eps)^2 * RMS^2).
    const double energy_degen_thresh =
        std::max(min_normal, 16.0 * mean_round * mean_round * energy_rms2);
    if (n >= 2 && std::isfinite(var_e) && var_e > energy_degen_thresh) {
        hp.magnitude_variance = var_e;
    } else {
        // Fallback when energy variance is degenerate: exact analytical
        // trace-matched force variance derived from
        // E[sum_i ||F(x_i)||^2] = c_nu * (sf2 / ell^2) * sum_i tr(J_i^T J_i).
        const double force_norm2 =
            (targets.size() > n)
                ? targets.tail(targets.size() - n).squaredNorm()
                : 0.0;
        const double c_nu = metricCoefficient(smoothness);
        if (force_norm2 > min_normal && jac_trace_sum > kMachEps) {
            hp.magnitude_variance =
                (hp.length_scale * hp.length_scale * force_norm2) /
                (c_nu * jac_trace_sum);
        } else if (force_norm2 > min_normal && n > 0 && dim > 0) {
            hp.magnitude_variance =
                (hp.residual_length_scale * hp.residual_length_scale *
                 force_norm2) /
                (kMatern52MetricCoeff * static_cast<double>(n * dim));
        } else if (energy_rms2 > min_normal) {
            hp.magnitude_variance = energy_rms2;
        } else {
            hp.magnitude_variance = fallback.magnitude_variance;
        }
    }
    if (!(hp.magnitude_variance > 0.0) ||
        !std::isfinite(hp.magnitude_variance)) {
        hp.magnitude_variance = fallback.magnitude_variance;
    }

    const double oas_var = SpectralMaternPullbackKernel::oasResidualVariance(
        prepared, hp.magnitude_variance, hp.length_scale,
        hp.residual_length_scale, smoothness);
    hp.residual_variance = (oas_var > 0.0 && std::isfinite(oas_var))
                               ? oas_var
                               : std::max(fallback.residual_variance,
                                          kMachEps * hp.magnitude_variance);
    return hp;
}

void requirePositiveFinite(double value, const char* name)
{
    if (!(value > 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) +
                                    " must be positive and finite");
    }
}

void requireNonNegativeFinite(double value, const char* name)
{
    if (!(value >= 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) +
                                    " must be non-negative and finite");
    }
}

double computeAnchorChartScaleFromJacobian(const Eigen::MatrixXd& j0,
                                           Eigen::Index chart_rank)
{
    const double frob_sq = j0.squaredNorm();
    const double denom =
        static_cast<double>(std::max<Eigen::Index>(1, chart_rank));
    const double rms = std::sqrt(frob_sq / denom);
    return (rms > kMachEps && std::isfinite(rms)) ? rms : 1.0;
}

// Oracle Approximating Shrinkage intensity rho (Chen et al., IEEE TSP 2010,
// Eq. 23):
//   rho = ((1 - 2/p) * tr(A^2) + tr(A)^2)
//       / ((n + 1 - 2/p) * (tr(A^2) - tr(A)^2 / p)).
// The sample count n is rgdesc_oas_sample_count. This kernel does not keep
// a copy of that rule.
Eigen::Index oasSampleCount(Eigen::Index active_rows, Eigen::Index n_atoms,
                            Eigen::Index n_frozen, bool periodic)
{
    if (active_rows < 0) active_rows = 0;
    if (n_atoms < 0) n_atoms = 0;
    if (n_frozen < 0) n_frozen = 0;
#if defined(GPR_HAS_RGDESC)
    const auto samples = rgdesc_oas_sample_count(
        static_cast<std::size_t>(active_rows),
        static_cast<std::size_t>(n_atoms), static_cast<std::size_t>(n_frozen),
        static_cast<std::uint8_t>(periodic ? 1 : 0));
    if (samples > static_cast<std::size_t>(
                      std::numeric_limits<Eigen::Index>::max()))
        return std::numeric_limits<Eigen::Index>::max();
    return static_cast<Eigen::Index>(samples);
#else
    (void)n_atoms;
    (void)n_frozen;
    (void)periodic;
    return active_rows;
#endif
}

struct ChartPopulation {
    Eigen::Index n_atoms = 0;
    Eigen::Index n_frozen = 0;
    bool periodic = false;
};

ChartPopulation chartPopulation(const geometry::CoordinateChart& chart)
{
    ChartPopulation population;
#if defined(GPR_HAS_RGDESC)
    if (const auto* descriptor =
            dynamic_cast<const RgdescPullbackChart*>(&chart)) {
        population.n_atoms = descriptor->atomCount();
        population.n_frozen = descriptor->frozenAtomCount();
        population.periodic = descriptor->isPeriodic();
    }
#else
    (void)chart;
#endif
    return population;
}

double oasShrinkage(double tr_a, double tr_a2, Eigen::Index p_dim,
                    Eigen::Index n_samples)
{
    if (p_dim <= 1 || n_samples == 0 || !(tr_a > kMachEps)) {
        return 1.0;
    }
    const double p = static_cast<double>(p_dim);
    const double n = static_cast<double>(n_samples);
    const double tr_sq = tr_a * tr_a;
    const double spread = tr_a2 - tr_sq / p;
    const double denom = (n + 1.0 - 2.0 / p) * spread;
    if (!(denom > kMachEps * tr_sq)) {
        return 1.0;
    }
    const double numer = (1.0 - 2.0 / p) * tr_a2 + tr_sq;
    return std::clamp(numer / denom, kMachEps, 1.0);
}

// Parameter-free OAS residual ratio lambda_oas / chart_scale^2 from anchor
// Jacobian J_0.
double computeAnchorOasRatioFromJacobian(const Eigen::MatrixXd& j0,
                                         double chart_scale,
                                         Eigen::Index horizontal_dim,
                                         const ChartPopulation& population,
                                         double* rho_out)
{
    const Eigen::MatrixXd a = j0.transpose() * j0;
    const double tr_a = a.trace();
    const Eigen::Index k_horiz =
        (horizontal_dim > 0)
            ? horizontal_dim
            : std::max<Eigen::Index>(1, std::min(j0.rows(), j0.cols()));
    const double mean_sv2 =
        std::max(tr_a / static_cast<double>(k_horiz), kMachEps);
    const double row_thresh = kMachEps * mean_sv2;
    Eigen::Index active_rows = 0;
    for (Eigen::Index r = 0; r < j0.rows(); ++r) {
        if (j0.row(r).squaredNorm() > row_thresh) {
            ++active_rows;
        }
    }
    const Eigen::Index n_samples = oasSampleCount(
        active_rows, population.n_atoms, population.n_frozen,
        population.periodic);
    const double rho = oasShrinkage(tr_a, a.squaredNorm(), k_horiz,
                                    std::max<Eigen::Index>(1, n_samples));
    if (rho_out != nullptr) *rho_out = rho;
    const double ratio = (rho >= 1.0 - kMachEps) ? 1.0 : (rho / (1.0 - rho));
    const double lambda_oas = ratio * mean_sv2;
    return lambda_oas / (chart_scale * chart_scale);
}

void scatterSymmetricPairBlock(Eigen::MatrixXd& cov, Eigen::Index n,
                               Eigen::Index dim, Eigen::Index i, Eigen::Index j,
                               double ee, const Eigen::RowVectorXd& eg,
                               const Eigen::VectorXd& ge,
                               const Eigen::MatrixXd& gg, double ef_sign)
{
    cov(i, j) = ee;
    cov(j, i) = ee;
    for (Eigen::Index d = 0; d < dim; ++d) {
        const Eigen::Index ri = (1 + d) * n + i;
        const Eigen::Index rj = (1 + d) * n + j;
        const double eg_val = ef_sign * eg(d);
        const double ge_val = ef_sign * ge(d);
        cov(i, rj) = eg_val;
        cov(rj, i) = eg_val;
        cov(ri, j) = ge_val;
        cov(j, ri) = ge_val;
    }
    for (Eigen::Index dl = 0; dl < dim; ++dl) {
        const Eigen::Index ri = (1 + dl) * n + i;
        for (Eigen::Index dr = 0; dr < dim; ++dr) {
            const Eigen::Index cj = (1 + dr) * n + j;
            const double val = gg(dl, dr);
            cov(ri, cj) = val;
            if (i != j) {
                cov(cj, ri) = val;
            }
        }
    }
}

// Chart values and Jacobians of rows a retaining kernel is asked for. A
// conditioned kernel evaluates its anchors and acquired rows again for every
// query of the band, and the descriptor with its Jacobian is the dominant
// cost of each; the rows themselves do not change between fits. Entries are
// keyed by the chart, its scale and the exact row, and the oldest unused
// entry leaves once the stored Jacobians exceed the byte budget.
class ChartPointMemo {
public:
    struct Entry {
        std::weak_ptr<const geometry::CoordinateChart> chart;
        const geometry::CoordinateChart* address = nullptr;
        double scale = 0.0;
        Eigen::VectorXd cartesian;
        Eigen::VectorXd coordinates;
        Eigen::MatrixXd jacobian;
    };

    bool find(const std::shared_ptr<const geometry::CoordinateChart>& chart,
              double scale, const Eigen::VectorXd& x,
              Eigen::VectorXd& coordinates, Eigen::MatrixXd& jacobian)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->address != chart.get() || it->scale != scale ||
                it->cartesian.size() != x.size() || it->cartesian != x)
                continue;
            if (it->chart.lock() != chart) {
                // The address was reused by another chart.
                bytes_ -= cost(*it);
                entries_.erase(it);
                return false;
            }
            coordinates = it->coordinates;
            jacobian = it->jacobian;
            entries_.splice(entries_.begin(), entries_, it);
            return true;
        }
        return false;
    }

    void store(const std::shared_ptr<const geometry::CoordinateChart>& chart,
               double scale, const Eigen::VectorXd& x,
               const Eigen::VectorXd& coordinates,
               const Eigen::MatrixXd& jacobian)
    {
        Entry entry{chart, chart.get(), scale, x, coordinates, jacobian};
        const std::size_t added = cost(entry);
        if (added > kByteBudget) return;
        std::lock_guard<std::mutex> lock(mutex_);
        entries_.push_front(std::move(entry));
        bytes_ += added;
        while (bytes_ > kByteBudget && entries_.size() > 1) {
            bytes_ -= cost(entries_.back());
            entries_.pop_back();
        }
    }

private:
    static constexpr std::size_t kByteBudget = std::size_t{192} << 20;

    static std::size_t cost(const Entry& entry)
    {
        return sizeof(double) *
               static_cast<std::size_t>(entry.cartesian.size() +
                                        entry.coordinates.size() +
                                        entry.jacobian.size());
    }

    std::mutex mutex_;
    std::list<Entry> entries_;
    std::size_t bytes_ = 0;
};

ChartPointMemo& chartPointMemo()
{
    static ChartPointMemo memo;
    return memo;
}

}  // namespace

SpectralMaternPullbackKernel::SpectralMaternPullbackKernel(
    std::shared_ptr<const geometry::CoordinateChart> chart, Config config)
    : chart_(std::move(chart)), smoothness_(config.smoothness)
{
    if (!chart_ || !chart_->valid()) {
        throw std::invalid_argument(
            "SpectralMaternPullbackKernel requires a valid coordinate chart");
    }
    requirePositiveFinite(config.magnitude_variance,
                          "kernel magnitude variance");
    requirePositiveFinite(config.length_scale, "kernel length scale");
    requireNonNegativeFinite(config.residual_variance,
                             "kernel residual variance");
    requirePositiveFinite(config.residual_length_scale,
                          "kernel residual length scale");
    if (!std::isfinite(config.chart_scale)) {
        throw std::invalid_argument("chart scale must be finite");
    }

    magnitude_variance_ = config.magnitude_variance;
    length_scale_ = config.length_scale;
    residual_variance_ = config.residual_variance;
    residual_length_scale_ = config.residual_length_scale;

    const Eigen::MatrixXd j0 = chart_->jacobian(chart_->anchor());
    if (!j0.allFinite()) {
        throw std::runtime_error(
            "SpectralMaternPullbackKernel anchor Jacobian is not finite");
    }
    chart_scale_ =
        (config.chart_scale > 0.0)
            ? config.chart_scale
            : computeAnchorChartScaleFromJacobian(j0, chart_->rank());
    double rho = 1.0;
    anchor_oas_residual_ = computeAnchorOasRatioFromJacobian(
        j0, chart_scale_, 0, chartPopulation(*chart_), &rho);
    anchor_oas_rho_ = rho;
}

SpectralMaternPullbackKernel::SpectralMaternPullbackKernel(
    std::shared_ptr<const geometry::CoordinateChart> chart,
    double magnitude_variance, double length_scale, Smoothness smoothness,
    double chart_scale, double residual_variance, double residual_length_scale,
    double anchor_oas_residual, Derivative derivative)
    : chart_(std::move(chart)),
      magnitude_variance_(magnitude_variance),
      length_scale_(length_scale),
      smoothness_(smoothness),
      chart_scale_(chart_scale),
      residual_variance_(residual_variance),
      residual_length_scale_(residual_length_scale),
      anchor_oas_residual_(anchor_oas_residual),
      derivative_(derivative)
{
}

double SpectralMaternPullbackKernel::oasResidualVariance(
    const geometry::CoordinateChart& chart, double magnitude_variance,
    double length_scale, double residual_length_scale, Smoothness smoothness,
    Eigen::Index horizontal_dim)
{
    if (!chart.valid()) {
        throw std::invalid_argument(
            "oasResidualVariance requires a valid coordinate chart");
    }
    requirePositiveFinite(magnitude_variance, "kernel magnitude variance");
    requirePositiveFinite(length_scale, "kernel length scale");
    requirePositiveFinite(residual_length_scale,
                          "kernel residual length scale");

    const Eigen::MatrixXd j0 = chart.jacobian(chart.anchor());
    if (!j0.allFinite()) {
        throw std::runtime_error(
            "oasResidualVariance anchor Jacobian is not finite");
    }
    const double s_phi = computeAnchorChartScaleFromJacobian(j0, chart.rank());
    const double oas_ratio = computeAnchorOasRatioFromJacobian(
        j0, s_phi, horizontal_dim, chartPopulation(chart), nullptr);
    const double c_nu = metricCoefficient(smoothness);
    const double scale_ratio = (residual_length_scale * residual_length_scale) /
                               (length_scale * length_scale);
    return (c_nu / kMatern52MetricCoeff) * magnitude_variance * scale_ratio *
           oas_ratio;
}

double SpectralMaternPullbackKernel::oasResidualVariance(
    const PreparedPullbackJoint& prepared, double magnitude_variance,
    double length_scale, double residual_length_scale, Smoothness smoothness)
{
    if (!prepared.valid() || !(prepared.anchor_oas_residual >= 0.0) ||
        !std::isfinite(prepared.anchor_oas_residual)) {
        throw std::invalid_argument(
            "oasResidualVariance requires a valid prepared cache");
    }
    requirePositiveFinite(magnitude_variance, "kernel magnitude variance");
    requirePositiveFinite(length_scale, "kernel length scale");
    requirePositiveFinite(residual_length_scale,
                          "kernel residual length scale");

    const double c_nu = metricCoefficient(smoothness);
    const double scale_ratio = (residual_length_scale * residual_length_scale) /
                               (length_scale * length_scale);
    return (c_nu / kMatern52MetricCoeff) * magnitude_variance * scale_ratio *
           prepared.anchor_oas_residual;
}

SpectralMaternPullbackKernel SpectralMaternPullbackKernel::withHyperparameters(
    double magnitude_variance, double length_scale, double residual_variance,
    double residual_length_scale) const
{
    requirePositiveFinite(magnitude_variance, "kernel magnitude variance");
    requirePositiveFinite(length_scale, "kernel length scale");
    requireNonNegativeFinite(residual_variance, "kernel residual variance");
    requirePositiveFinite(residual_length_scale,
                          "kernel residual length scale");
    return SpectralMaternPullbackKernel(
        chart_, magnitude_variance, length_scale, smoothness_, chart_scale_,
        residual_variance, residual_length_scale, anchor_oas_residual_,
        derivative_);
}

SpectralMaternPullbackKernel SpectralMaternPullbackKernel::withHyperparameters(
    const Hyperparameters& hyperparameters) const
{
    return withHyperparameters(hyperparameters.magnitude_variance,
                               hyperparameters.length_scale,
                               hyperparameters.residual_variance,
                               hyperparameters.residual_length_scale);
}

SpectralMaternPullbackKernel::PreparedPullbackJoint
SpectralMaternPullbackKernel::prepareJoint(
    const Eigen::MatrixXd& positions) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    const Eigen::Index chart_dim = chart_->rank();
    const auto points = evaluatePoints(positions);
    const Eigen::Index n = positions.rows();

    PreparedPullbackJoint prepared;
    prepared.n = n;
    prepared.dim = dimensions;
    prepared.chart_dim = chart_dim;
    prepared.chart_scale = chart_scale_;
    prepared.anchor_oas_residual = anchor_oas_residual_;
    if (n == 0) {
        return prepared;
    }

    const std::size_t n_pairs =
        static_cast<std::size_t>(n) * static_cast<std::size_t>(n + 1) / 2U;
    prepared.pairs.reserve(n_pairs);

    // Stack scale-normalized Jacobians horizontally into J_all (chart_dim x
    // n * dim) so all upper-triangle Gram products J_tilde_i^T J_tilde_j are
    // computed via fast BLAS-3 GEMM row blocks.
    Eigen::MatrixXd j_all(chart_dim, n * dimensions);
    for (Eigen::Index k = 0; k < n; ++k) {
        j_all.middleCols(k * dimensions, dimensions) =
            points[static_cast<std::size_t>(k)].jacobian;
    }

    Eigen::VectorXd delta(chart_dim);
    for (Eigen::Index i = 0; i < n; ++i) {
        const auto& left = points[static_cast<std::size_t>(i)];
        const Eigen::Index rem = n - i;
        const Eigen::MatrixXd gram_row =
            left.jacobian.transpose() *
            j_all.middleCols(i * dimensions, rem * dimensions);

        for (Eigen::Index j = i; j < n; ++j) {
            PreparedPullbackJoint::PairInvariant pair;
            pair.i = i;
            pair.j = j;

            const auto gram_block =
                gram_row.middleCols((j - i) * dimensions, dimensions);
            if (i == j) {
                pair.desc_dist2 = 0.0;
                pair.left_proj = Eigen::VectorXd::Zero(dimensions);
                pair.right_proj = Eigen::VectorXd::Zero(dimensions);
                pair.jac_gram = 0.5 * (gram_block + gram_block.transpose());
                pair.cart_dx = Eigen::VectorXd::Zero(dimensions);
                pair.cart_dist2 = 0.0;
            } else {
                const auto& right = points[static_cast<std::size_t>(j)];
                delta = left.coordinates - right.coordinates;
                pair.desc_dist2 = delta.squaredNorm();
                pair.left_proj.resize(dimensions);
                pair.left_proj.noalias() = left.jacobian.transpose() * delta;
                pair.right_proj.resize(dimensions);
                pair.right_proj.noalias() = right.jacobian.transpose() * delta;
                pair.jac_gram = gram_block;
                pair.cart_dx = left.cartesian - right.cartesian;
                pair.cart_dist2 = pair.cart_dx.squaredNorm();
            }
            prepared.pairs.push_back(std::move(pair));
        }
    }

    return prepared;
}

void SpectralMaternPullbackKernel::setMagnitudeVariance(double value)
{
    requirePositiveFinite(value, "kernel magnitude variance");
    magnitude_variance_ = value;
}

void SpectralMaternPullbackKernel::setLengthScale(double value)
{
    requirePositiveFinite(value, "kernel length scale");
    length_scale_ = value;
}

void SpectralMaternPullbackKernel::setResidualVariance(double value)
{
    requireNonNegativeFinite(value, "kernel residual variance");
    residual_variance_ = value;
}

void SpectralMaternPullbackKernel::setResidualLengthScale(double value)
{
    requirePositiveFinite(value, "kernel residual length scale");
    residual_length_scale_ = value;
}

SpectralMaternPullbackKernel::RadialJets
SpectralMaternPullbackKernel::evaluateRadial(double q, double variance,
                                             Smoothness smoothness)
{
    const double q_clamped = std::max(0.0, q);
    if (smoothness == Smoothness::Matern52) {
        if (q_clamped == 0.0) {
            return RadialJets{
                variance,
                kMatern52D1Coeff * variance,
                kMatern52D2Coeff * variance,
                0.0,
                0.0,
            };
        }
        const double r = std::sqrt(kMatern52ScaleFactor * q_clamped);
        const double e = std::exp(-r);
        const double r_guard = std::sqrt(kMachEps);
        const double d3 =
            (r > r_guard) ? (kMatern52D3Coeff * variance * e / r) : 0.0;
        return RadialJets{
            variance * (1.0 + r + kMatern52QuadCoeff * r * r) * e,
            kMatern52D1Coeff * variance * (1.0 + r) * e,
            kMatern52D2Coeff * variance * e,
            d3,
            kMatern52QD3Coeff * variance * r * e,
        };
    }
    // Smoothness::Matern72 (nu = 7/2, globally C^3 even at q = 0)
    if (q_clamped == 0.0) {
        return RadialJets{
            variance,
            3.0 * kMatern72D1Coeff * variance,
            kMatern72D2Coeff * variance,
            kMatern72D3Coeff * variance,
            0.0,
        };
    }
    const double r = std::sqrt(kMatern72ScaleFactor * q_clamped);
    const double r2 = r * r;
    const double e = std::exp(-r);
    return RadialJets{
        variance *
            (1.0 + r + kMatern72QuadCoeff * r2 + kMatern72CubicCoeff * r2 * r) *
            e,
        kMatern72D1Coeff * variance * (3.0 + 3.0 * r + r2) * e,
        kMatern72D2Coeff * variance * (1.0 + r) * e,
        kMatern72D3Coeff * variance * e,
        kMatern72QD3Coeff * variance * r2 * e,
    };
}

double SpectralMaternPullbackKernel::radialChannelEntry(
    const RadialJets& jets, double q, double inv_l2, double left_delta,
    double right_delta, double tangent_inner, Eigen::Index left_channel,
    Eigen::Index right_channel, bool log_length_derivative)
{
    if (!log_length_derivative) {
        if (left_channel < 0 && right_channel < 0) {
            return jets.value;
        }
        if (left_channel < 0) {
            return -2.0 * inv_l2 * right_delta * jets.d1;
        }
        if (right_channel < 0) {
            return 2.0 * inv_l2 * left_delta * jets.d1;
        }
        return -4.0 * inv_l2 * inv_l2 * left_delta * right_delta * jets.d2 -
               2.0 * inv_l2 * tangent_inner * jets.d1;
    }

    if (left_channel < 0 && right_channel < 0) {
        return -2.0 * q * jets.d1;
    }
    const double c1 = jets.d1 + q * jets.d2;
    if (left_channel < 0) {
        return 4.0 * inv_l2 * right_delta * c1;
    }
    if (right_channel < 0) {
        return -4.0 * inv_l2 * left_delta * c1;
    }
    return 8.0 * inv_l2 * inv_l2 * left_delta * right_delta *
               (2.0 * jets.d2 + jets.q_d3) +
           4.0 * inv_l2 * tangent_inner * c1;
}

void SpectralMaternPullbackKernel::validateChannel(
    Eigen::Index channel, Eigen::Index dimensions) const
{
    if (channel < -1 || channel >= dimensions) {
        throw std::invalid_argument(
            "SpectralMaternPullbackKernel channel is outside geometry "
            "dimension");
    }
}

void SpectralMaternPullbackKernel::validatePrepared(
    const PreparedPullbackJoint& prepared) const
{
    if (!prepared.valid()) {
        throw std::invalid_argument(
            "SpectralMaternPullbackKernel prepared cache is invalid");
    }
    if (prepared.dim != chart_->anchor().size() ||
        prepared.chart_dim != chart_->rank()) {
        throw std::invalid_argument(
            "SpectralMaternPullbackKernel prepared cache dimensions do not "
            "match chart");
    }
    if (prepared.chart_scale != chart_scale_) {
        throw std::invalid_argument(
            "SpectralMaternPullbackKernel prepared cache chart_scale does not "
            "match kernel chartScale()");
    }
}

void SpectralMaternPullbackKernel::evaluateSinglePoint(
    const Eigen::VectorXd& x, Eigen::VectorXd& scaled_coords,
    Eigen::MatrixXd& scaled_jac) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    if (x.size() != dimensions || !x.allFinite()) {
        throw std::invalid_argument(
            "SpectralMaternPullbackKernel position has invalid shape or "
            "values");
    }
    Eigen::VectorXd coords;
    Eigen::MatrixXd jac;
#ifdef GPR_HAS_RGDESC
    if (const auto* rgdesc_chart =
            dynamic_cast<const RgdescPullbackChart*>(chart_.get());
        rgdesc_chart != nullptr) {
        rgdesc_chart->evaluateWithJacobian(x, coords, jac);
    } else {
        coords = chart_->coordinates(x);
        jac = chart_->jacobian(x);
    }
#else
    coords = chart_->coordinates(x);
    jac = chart_->jacobian(x);
#endif
    if (coords.size() != chart_->rank() || jac.rows() != chart_->rank() ||
        jac.cols() != dimensions || !coords.allFinite() || !jac.allFinite()) {
        throw std::runtime_error(
            "SpectralMaternPullbackKernel chart evaluation is invalid");
    }
    const double inv_scale = 1.0 / chart_scale_;
    scaled_coords = coords * inv_scale;
    scaled_jac = jac * inv_scale;
}

bool SpectralMaternPullbackKernel::computeChartCurvatureTerm(
    const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
    const Eigen::VectorXd& scaled_chart_gradient,
    Eigen::VectorXd& curvature_out) const
{
    const Eigen::Index dof = position.size();
    const double v_norm = direction.norm();
    if (v_norm == 0.0 || scaled_chart_gradient.isZero(0.0)) {
        curvature_out = Eigen::VectorXd::Zero(dof);
        return true;
    }

    // J_z(x) = J_Phi(x) / s  ==>  (D_v J_z(x))^T g_z = (D_v J_Phi(x))^T (g_z /
    // s).
    const Eigen::VectorXd raw_weight = scaled_chart_gradient / chart_scale_;
    if (!raw_weight.allFinite()) {
        curvature_out.resize(0);
        return false;
    }

    // Path 1: Linear affine charts have identically zero second derivatives.
    if (dynamic_cast<const geometry::AffineCoordinateChart*>(chart_.get()) !=
        nullptr) {
        curvature_out = Eigen::VectorXd::Zero(dof);
        return true;
    }

    // Path 2: O(1) matrix-free exact weighted Hessian-vector product on
    // RgdescPullbackChart (rgdesc v0.2.0+).
#ifdef GPR_HAS_RGDESC
    if (const auto* rgdesc_chart =
            dynamic_cast<const RgdescPullbackChart*>(chart_.get());
        rgdesc_chart != nullptr && rgdesc_chart->supportsSecondOrder()) {
        try {
            curvature_out = rgdesc_chart->weightedHessianVector(
                position, direction, raw_weight);
        } catch (const rgdesc::Error&) {
            curvature_out.resize(0);
            return false;
        }
        return curvature_out.size() == dof && curvature_out.allFinite();
    }
#endif

    // Path 3: Any CoordinateChart exposing an analytic directional Jacobian.
    if (chart_->providesDirectionalJacobian()) {
        Eigen::MatrixXd dj;
        try {
            dj = chart_->directionalJacobian(position, direction);
        } catch (const geometry::UndefinedInternalCoordinate&) {
            curvature_out.resize(0);
            return false;
        }
        if (dj.rows() != raw_weight.size() || dj.cols() != dof ||
            !dj.allFinite()) {
            curvature_out.resize(0);
            return false;
        }
        curvature_out = (dj.transpose().cast<long double>() *
                         raw_weight.cast<long double>())
                            .cast<double>();
        return curvature_out.allFinite();
    }

    // Path 4: Generic nonlinear CoordinateChart fallback using adaptive
    // central-difference JVP of J(x)^T w along the unit tangent v_hat with
    // step delta = eps^{1/3} * max(1, ||x||_inf), equivalent to
    // h = eps^{1/3} * max(1, ||x||_inf) / ||v||_2 without overflow for tiny
    // ||v||_2, balancing O(delta^2) truncation against O(eps / delta) roundoff.
    const double x_scale = std::max(1.0, position.lpNorm<Eigen::Infinity>());
    const double step = std::cbrt(kMachEps) * x_scale;
    if (!(step > 0.0) || !std::isfinite(step)) {
        curvature_out.resize(0);
        return false;
    }
    const Eigen::VectorXd unit_dir = direction / v_norm;
    if (!unit_dir.allFinite()) {
        curvature_out.resize(0);
        return false;
    }
    Eigen::MatrixXd j_plus;
    Eigen::MatrixXd j_minus;
    try {
        j_plus = chart_->jacobian(position + step * unit_dir);
        j_minus = chart_->jacobian(position - step * unit_dir);
    } catch (const geometry::UndefinedInternalCoordinate&) {
        curvature_out.resize(0);
        return false;
    }
    if (j_plus.rows() != raw_weight.size() || j_plus.cols() != dof ||
        j_minus.rows() != raw_weight.size() || j_minus.cols() != dof ||
        !j_plus.allFinite() || !j_minus.allFinite()) {
        curvature_out.resize(0);
        return false;
    }
    const ExtendedVector w_ld = raw_weight.cast<long double>();
    const ExtendedVector gp = j_plus.transpose().cast<long double>() * w_ld;
    const ExtendedVector gm = j_minus.transpose().cast<long double>() * w_ld;
    const long double scale = static_cast<long double>(v_norm) /
                              (2.0L * static_cast<long double>(step));
    curvature_out = ((gp - gm) * scale).cast<double>();
    return curvature_out.allFinite();
}

std::vector<SpectralMaternPullbackKernel::ChartPoint>
SpectralMaternPullbackKernel::evaluatePoints(
    const Eigen::MatrixXd& positions) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    if (positions.cols() != dimensions || !positions.allFinite()) {
        throw std::invalid_argument(
            "SpectralMaternPullbackKernel positions have invalid shape or "
            "values");
    }
    std::vector<ChartPoint> points;
    points.reserve(static_cast<std::size_t>(positions.rows()));
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        const Eigen::VectorXd x = positions.row(row).transpose();
        Eigen::VectorXd scaled_coords;
        Eigen::MatrixXd scaled_jac;
        if (!retain_chart_points_) {
            evaluateSinglePoint(x, scaled_coords, scaled_jac);
        } else if (!chartPointMemo().find(chart_, chart_scale_, x,
                                          scaled_coords, scaled_jac)) {
            evaluateSinglePoint(x, scaled_coords, scaled_jac);
            chartPointMemo().store(chart_, chart_scale_, x, scaled_coords,
                                   scaled_jac);
        }
        points.push_back(
            ChartPoint{x, std::move(scaled_coords), std::move(scaled_jac)});
    }
    return points;
}

SpectralMaternPullbackKernel::PairBlock
SpectralMaternPullbackKernel::evaluatePairBlock(const ChartPoint& left,
                                                const ChartPoint& right) const
{
    const Eigen::Index dim = left.cartesian.size();
    PairBlock out;
    out.ee = 0.0;
    out.eg = Eigen::RowVectorXd::Zero(dim);
    out.ge = Eigen::VectorXd::Zero(dim);
    out.gg = Eigen::MatrixXd::Zero(dim, dim);

    const bool want_pullback =
        (derivative_ == Derivative::Value ||
         derivative_ == Derivative::LogMagnitudeVariance ||
         derivative_ == Derivative::LogLengthScale);
    if (want_pullback) {
        const Eigen::VectorXd delta = left.coordinates - right.coordinates;
        const double inv_l2 = 1.0 / (length_scale_ * length_scale_);
        const double q = inv_l2 * delta.squaredNorm();
        const RadialJets jets =
            evaluateRadial(q, magnitude_variance_, smoothness_);
        const Eigen::VectorXd dL = left.jacobian.transpose() * delta;
        const Eigen::VectorXd dR = right.jacobian.transpose() * delta;
        const Eigen::MatrixXd gram = left.jacobian.transpose() * right.jacobian;
        const Eigen::MatrixXd outer_lr = dL * dR.transpose();

        if (derivative_ != Derivative::LogLengthScale) {
            out.ee += jets.value;
            out.eg.noalias() += (-2.0 * inv_l2 * jets.d1) * dR.transpose();
            out.ge.noalias() += (2.0 * inv_l2 * jets.d1) * dL;
            out.gg.noalias() += (-4.0 * inv_l2 * inv_l2 * jets.d2) * outer_lr;
            out.gg.noalias() += (-2.0 * inv_l2 * jets.d1) * gram;
        } else {
            const double c1 = jets.d1 + q * jets.d2;
            out.ee += -2.0 * q * jets.d1;
            out.eg.noalias() += (4.0 * inv_l2 * c1) * dR.transpose();
            out.ge.noalias() += (-4.0 * inv_l2 * c1) * dL;
            out.gg.noalias() +=
                (8.0 * inv_l2 * inv_l2 * (2.0 * jets.d2 + jets.q_d3)) *
                outer_lr;
            out.gg.noalias() += (4.0 * inv_l2 * c1) * gram;
        }
    }

    const bool want_residual =
        (residual_variance_ > 0.0) &&
        (derivative_ == Derivative::Value ||
         derivative_ == Derivative::LogResidualVariance ||
         derivative_ == Derivative::LogResidualLengthScale);
    if (want_residual) {
        const Eigen::VectorXd dx = left.cartesian - right.cartesian;
        const double inv_lp2 =
            1.0 / (residual_length_scale_ * residual_length_scale_);
        const double q_iso = inv_lp2 * dx.squaredNorm();
        const RadialJets iso_jets =
            evaluateRadial(q_iso, residual_variance_, Smoothness::Matern52);
        const Eigen::MatrixXd outer_x = dx * dx.transpose();

        if (derivative_ != Derivative::LogResidualLengthScale) {
            out.ee += iso_jets.value;
            out.eg.noalias() += (-2.0 * inv_lp2 * iso_jets.d1) * dx.transpose();
            out.ge.noalias() += (2.0 * inv_lp2 * iso_jets.d1) * dx;
            out.gg.noalias() +=
                (-4.0 * inv_lp2 * inv_lp2 * iso_jets.d2) * outer_x;
            out.gg.diagonal().array() += -2.0 * inv_lp2 * iso_jets.d1;
        } else {
            const double ic1 = iso_jets.d1 + q_iso * iso_jets.d2;
            out.ee += -2.0 * q_iso * iso_jets.d1;
            out.eg.noalias() += (4.0 * inv_lp2 * ic1) * dx.transpose();
            out.ge.noalias() += (-4.0 * inv_lp2 * ic1) * dx;
            out.gg.noalias() += (8.0 * inv_lp2 * inv_lp2 *
                                 (2.0 * iso_jets.d2 + iso_jets.q_d3)) *
                                outer_x;
            out.gg.diagonal().array() += 4.0 * inv_lp2 * ic1;
        }
    }

    return out;
}

double SpectralMaternPullbackKernel::pairEntry(const ChartPoint& left,
                                               const ChartPoint& right,
                                               Eigen::Index left_channel,
                                               Eigen::Index right_channel) const
{
    double result = 0.0;
    const bool want_pullback =
        (derivative_ == Derivative::Value ||
         derivative_ == Derivative::LogMagnitudeVariance ||
         derivative_ == Derivative::LogLengthScale);
    if (want_pullback) {
        const Eigen::VectorXd delta = left.coordinates - right.coordinates;
        const double inv_l2 = 1.0 / (length_scale_ * length_scale_);
        const double q = inv_l2 * delta.squaredNorm();
        const RadialJets jets =
            evaluateRadial(q, magnitude_variance_, smoothness_);
        const double left_delta =
            left_channel < 0 ? 0.0 : left.jacobian.col(left_channel).dot(delta);
        const double right_delta =
            right_channel < 0 ? 0.0
                              : right.jacobian.col(right_channel).dot(delta);
        const double tangent =
            (left_channel < 0 || right_channel < 0)
                ? 0.0
                : left.jacobian.col(left_channel)
                      .dot(right.jacobian.col(right_channel));
        result += radialChannelEntry(jets, q, inv_l2, left_delta, right_delta,
                                     tangent, left_channel, right_channel,
                                     derivative_ == Derivative::LogLengthScale);
    }

    const bool want_residual =
        (residual_variance_ > 0.0) &&
        (derivative_ == Derivative::Value ||
         derivative_ == Derivative::LogResidualVariance ||
         derivative_ == Derivative::LogResidualLengthScale);
    if (want_residual) {
        const Eigen::VectorXd dx = left.cartesian - right.cartesian;
        const double inv_lp2 =
            1.0 / (residual_length_scale_ * residual_length_scale_);
        const double q_iso = inv_lp2 * dx.squaredNorm();
        const RadialJets iso_jets =
            evaluateRadial(q_iso, residual_variance_, Smoothness::Matern52);
        const double dx_l = left_channel < 0 ? 0.0 : dx(left_channel);
        const double dx_r = right_channel < 0 ? 0.0 : dx(right_channel);
        const double eye =
            (left_channel >= 0 && left_channel == right_channel) ? 1.0 : 0.0;
        result += radialChannelEntry(
            iso_jets, q_iso, inv_lp2, dx_l, dx_r, eye, left_channel,
            right_channel, derivative_ == Derivative::LogResidualLengthScale);
    }

    return result;
}

Eigen::MatrixXd SpectralMaternPullbackKernel::localGradientMetric(
    const Eigen::VectorXd& position) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    if (position.size() != dimensions || !position.allFinite()) {
        throw std::invalid_argument(
            "localGradientMetric position has invalid shape or values");
    }
    const Eigen::MatrixXd jac = chart_->jacobian(position) / chart_scale_;
    const double c_nu = metricCoefficient(smoothness_);
    const double alpha =
        c_nu * magnitude_variance_ / (length_scale_ * length_scale_);
    Eigen::MatrixXd metric = alpha * (jac.transpose() * jac);
    if (residual_variance_ > 0.0) {
        const double beta = kMatern52MetricCoeff * residual_variance_ /
                            (residual_length_scale_ * residual_length_scale_);
        metric.diagonal().array() += beta;
    }
    return metric;
}

double SpectralMaternPullbackKernel::effectiveMetricRegularization()
    const noexcept
{
    if (residual_variance_ <= 0.0) {
        return 0.0;
    }
    const double c_nu = metricCoefficient(smoothness_);
    const double alpha =
        c_nu * magnitude_variance_ /
        (length_scale_ * length_scale_ * chart_scale_ * chart_scale_);
    const double beta = kMatern52MetricCoeff * residual_variance_ /
                        (residual_length_scale_ * residual_length_scale_);
    return beta / alpha;
}

Eigen::VectorXd SpectralMaternPullbackKernel::energyDiagonal(
    const Eigen::MatrixXd& positions) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    if (positions.cols() != dimensions || !positions.allFinite()) {
        throw std::invalid_argument(
            "SpectralMaternPullbackKernel positions have invalid shape or "
            "values");
    }
    double diag = 0.0;
    if (derivative_ == Derivative::Value) {
        diag = magnitude_variance_ + residual_variance_;
    } else if (derivative_ == Derivative::LogMagnitudeVariance) {
        diag = magnitude_variance_;
    } else if (derivative_ == Derivative::LogResidualVariance) {
        diag = residual_variance_;
    }
    return Eigen::VectorXd::Constant(positions.rows(), diag);
}

Eigen::MatrixXd SpectralMaternPullbackKernel::covarianceBlock(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
    Eigen::Index right_channel) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    validateChannel(left_channel, dimensions);
    validateChannel(right_channel, dimensions);
    const auto left = evaluatePoints(left_positions);
    const auto right = evaluatePoints(right_positions);
    Eigen::MatrixXd block(left_positions.rows(), right_positions.rows());
    for (Eigen::Index i = 0; i < block.rows(); ++i) {
        for (Eigen::Index j = 0; j < block.cols(); ++j) {
            block(i, j) = pairEntry(left[static_cast<std::size_t>(i)],
                                    right[static_cast<std::size_t>(j)],
                                    left_channel, right_channel);
        }
    }
    return block;
}

Eigen::MatrixXd
SpectralMaternPullbackKernel::jointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    const auto left = evaluatePoints(left_positions);
    const auto right = evaluatePoints(right_positions);
    const Eigen::Index n_left = left_positions.rows();
    const Eigen::Index n_right = right_positions.rows();
    const Eigen::Index n_channels = 1 + dimensions;

    Eigen::MatrixXd cov(n_channels * n_left, n_channels * n_right);
    for (Eigen::Index i = 0; i < n_left; ++i) {
        for (Eigen::Index j = 0; j < n_right; ++j) {
            const PairBlock blk =
                evaluatePairBlock(left[static_cast<std::size_t>(i)],
                                  right[static_cast<std::size_t>(j)]);
            cov(i, j) = blk.ee;
            for (Eigen::Index d = 0; d < dimensions; ++d) {
                cov(i, (1 + d) * n_right + j) = blk.eg(d);
                cov((1 + d) * n_left + i, j) = blk.ge(d);
            }
            for (Eigen::Index dl = 0; dl < dimensions; ++dl) {
                const Eigen::Index row = (1 + dl) * n_left + i;
                for (Eigen::Index dr = 0; dr < dimensions; ++dr) {
                    cov(row, (1 + dr) * n_right + j) = blk.gg(dl, dr);
                }
            }
        }
    }
    return cov;
}

Eigen::MatrixXd SpectralMaternPullbackKernel::jointEnergyGradientCovariance(
    const Eigen::MatrixXd& positions) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    const auto points = evaluatePoints(positions);
    const Eigen::Index n = positions.rows();
    const Eigen::Index n_channels = 1 + dimensions;

    Eigen::MatrixXd cov(n_channels * n, n_channels * n);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = i; j < n; ++j) {
            const PairBlock blk =
                evaluatePairBlock(points[static_cast<std::size_t>(i)],
                                  points[static_cast<std::size_t>(j)]);
            scatterSymmetricPairBlock(cov, n, dimensions, i, j, blk.ee, blk.eg,
                                      blk.ge, blk.gg, kGradientSign);
        }
    }
    return cov;
}

KernelOperator::MeanFunction SpectralMaternPullbackKernel::prepareMean(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    if (derivative_ != Derivative::Value) {
        return {};
    }
    const Eigen::Index n = training.rows();
    const Eigen::Index dof = chart_->anchor().size();
    if (training.cols() != dof || !training.allFinite() ||
        weights.size() != n * (dof + 1) || !weights.allFinite()) {
        throw std::invalid_argument(
            "SpectralMaternPullbackKernel prepareMean inputs have invalid "
            "shape or values");
    }
    if (n == 0) {
        return [dof](const Eigen::MatrixXd& query) -> Eigen::VectorXd {
            if (query.cols() != dof || !query.allFinite()) {
                throw std::invalid_argument(
                    "SpectralMaternPullbackKernel query positions have invalid "
                    "shape or values");
            }
            return Eigen::VectorXd::Zero(query.rows() * (dof + 1));
        };
    }

    const auto points = evaluatePoints(training);
    std::vector<PullbackTrainingSite> training_sites;
    training_sites.reserve(static_cast<std::size_t>(n));
    for (Eigen::Index row = 0; row < n; ++row) {
        const auto& pt = points[static_cast<std::size_t>(row)];
        Eigen::VectorXd w_g(dof);
        for (Eigen::Index d = 0; d < dof; ++d) {
            w_g(d) = weights((d + 1) * n + row);
        }
        training_sites.push_back(PullbackTrainingSite{
            pt.cartesian,
            pt.coordinates,
            (pt.jacobian * w_g).cast<long double>(),
            w_g.cast<long double>(),
            static_cast<long double>(weights(row)),
        });
    }

    const long double sf2 = static_cast<long double>(magnitude_variance_);
    const long double inv_l2 = 1.0L / (static_cast<long double>(length_scale_) *
                                       static_cast<long double>(length_scale_));
    const Smoothness smooth = smoothness_;
    const bool has_residual = (residual_variance_ > 0.0);
    const long double rsf2 = static_cast<long double>(residual_variance_);
    const long double inv_lp2 =
        has_residual
            ? (1.0L / (static_cast<long double>(residual_length_scale_) *
                       static_cast<long double>(residual_length_scale_)))
            : 0.0L;
    auto sites_ptr = std::make_shared<const std::vector<PullbackTrainingSite>>(
        std::move(training_sites));

    return [kernel = *this, sites = std::move(sites_ptr), dof, sf2, inv_l2,
            smooth, has_residual, rsf2,
            inv_lp2](const Eigen::MatrixXd& query) -> Eigen::VectorXd {
        if (query.cols() != dof || !query.allFinite()) {
            throw std::invalid_argument(
                "SpectralMaternPullbackKernel query positions have invalid "
                "shape or values");
        }
        const Eigen::Index m = query.rows();
        const Eigen::Index rank = kernel.chart().rank();
        Eigen::VectorXd prediction = Eigen::VectorXd::Zero(m * (dof + 1));
        Eigen::VectorXd z_q;
        Eigen::MatrixXd j_q;
        for (Eigen::Index q_idx = 0; q_idx < m; ++q_idx) {
            const Eigen::VectorXd x_q = query.row(q_idx).transpose();
            kernel.evaluateSinglePoint(x_q, z_q, j_q);
            long double energy = 0.0L;
            ExtendedVector chart_grad = ExtendedVector::Zero(rank);
            ExtendedVector res_grad = ExtendedVector::Zero(dof);
            for (const auto& site: *sites) {
                const ExtendedVector delta =
                    (z_q - site.scaled_coords).cast<long double>();
                const long double q = inv_l2 * delta.squaredNorm();
                const RadialJetsLD jets = evaluateRadialLD(q, sf2, smooth);
                const long double a1 = -2.0L * inv_l2 * jets.d1;
                const long double a2 = 4.0L * inv_l2 * inv_l2 * jets.d2;
                const long double delta_dot_u = delta.dot(site.chart_u);
                energy += site.weight_e * jets.value + a1 * delta_dot_u;
                const long double s1 = site.weight_e * a1 + a2 * delta_dot_u;
                chart_grad += -s1 * delta + a1 * site.chart_u;

                if (has_residual) {
                    const ExtendedVector dx =
                        (x_q - site.cartesian).cast<long double>();
                    const long double q_iso = inv_lp2 * dx.squaredNorm();
                    const RadialJetsLD iso =
                        evaluateRadialLD(q_iso, rsf2, Smoothness::Matern52);
                    const long double b1 = -2.0L * inv_lp2 * iso.d1;
                    const long double b2 = 4.0L * inv_lp2 * inv_lp2 * iso.d2;
                    const long double dx_dot_wg = dx.dot(site.cart_wg);
                    energy += site.weight_e * iso.value + b1 * dx_dot_wg;
                    const long double t1 = site.weight_e * b1 + b2 * dx_dot_wg;
                    res_grad += -t1 * dx + b1 * site.cart_wg;
                }
            }
            prediction(q_idx) = static_cast<double>(energy);
            const ExtendedVector cart_grad =
                j_q.transpose().cast<long double>() * chart_grad + res_grad;
            for (Eigen::Index d = 0; d < dof; ++d) {
                prediction((d + 1) * m + q_idx) =
                    static_cast<double>(cart_grad(d));
            }
        }
        return prediction;
    };
}

Eigen::VectorXd SpectralMaternPullbackKernel::applyJointCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions,
    const Eigen::VectorXd& weights) const
{
    if (derivative_ != Derivative::Value) {
        return KernelOperator::applyJointCrossCovariance(
            left_positions, right_positions, weights);
    }
    return prepareMean(right_positions, weights)(left_positions);
}

KernelOperator::MeanHessianPreparation
SpectralMaternPullbackKernel::prepareMeanHessian(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    if (derivative_ != Derivative::Value) {
        return {};
    }
    const Eigen::Index n = training.rows();
    const Eigen::Index dof = chart_->anchor().size();
    const Eigen::Index rank = chart_->rank();
    if (n <= 0 || dof <= 0 || training.cols() != dof ||
        weights.size() != n * (dof + 1) || !training.allFinite() ||
        !weights.allFinite()) {
        return [](const Eigen::VectorXd&) -> HessianAction { return {}; };
    }

    std::vector<PullbackTrainingSite> training_sites;
    try {
        const auto points = evaluatePoints(training);
        training_sites.reserve(static_cast<std::size_t>(n));
        for (Eigen::Index row = 0; row < n; ++row) {
            const auto& pt = points[static_cast<std::size_t>(row)];
            Eigen::VectorXd w_g(dof);
            for (Eigen::Index d = 0; d < dof; ++d) {
                w_g(d) = weights((d + 1) * n + row);
            }
            training_sites.push_back(PullbackTrainingSite{
                pt.cartesian,
                pt.coordinates,
                (pt.jacobian * w_g).cast<long double>(),
                w_g.cast<long double>(),
                static_cast<long double>(weights(row)),
            });
        }
    } catch (...) {
        return [](const Eigen::VectorXd&) -> HessianAction { return {}; };
    }

    const long double sf2 = static_cast<long double>(magnitude_variance_);
    const long double inv_l2 = 1.0L / (static_cast<long double>(length_scale_) *
                                       static_cast<long double>(length_scale_));
    const long double inv_l4 = inv_l2 * inv_l2;
    const long double inv_l6 = inv_l4 * inv_l2;
    const Smoothness smooth = smoothness_;
    const bool has_residual = (residual_variance_ > 0.0);
    const long double rsf2 = static_cast<long double>(residual_variance_);
    const long double inv_lp2 =
        has_residual
            ? (1.0L / (static_cast<long double>(residual_length_scale_) *
                       static_cast<long double>(residual_length_scale_)))
            : 0.0L;
    const long double inv_lp4 = inv_lp2 * inv_lp2;
    const long double inv_lp6 = inv_lp4 * inv_lp2;
    auto sites_ptr = std::make_shared<const std::vector<PullbackTrainingSite>>(
        std::move(training_sites));

    return [kernel = *this, sites = std::move(sites_ptr), dof, rank, sf2,
            inv_l2, inv_l4, inv_l6, smooth, has_residual, rsf2, inv_lp2,
            inv_lp4,
            inv_lp6](const Eigen::VectorXd& position) -> HessianAction {
        if (position.size() != dof || !position.allFinite()) {
            return {};
        }
        Eigen::VectorXd z_q;
        Eigen::MatrixXd j_q;
        try {
            kernel.evaluateSinglePoint(position, z_q, j_q);
        } catch (...) {
            return {};
        }

        // Precompute query-point radial jets and chart gradient once per
        // position so repeated directional HVPs at this geometry perform zero
        // descriptor evaluations and zero radial exponentials.
        std::vector<QuerySiteJet> pullback_jets;
        pullback_jets.reserve(sites->size());
        std::vector<QuerySiteJet> residual_jets;
        if (has_residual) {
            residual_jets.reserve(sites->size());
        }

        ExtendedVector chart_grad = ExtendedVector::Zero(rank);
        for (const auto& site: *sites) {
            const ExtendedVector delta =
                (z_q - site.scaled_coords).cast<long double>();
            const long double q = inv_l2 * delta.squaredNorm();
            const RadialJetsLD jets = evaluateRadialLD(q, sf2, smooth);
            const long double a1 = -2.0L * inv_l2 * jets.d1;
            const long double a2 = 4.0L * inv_l4 * jets.d2;
            const long double a3 = -8.0L * inv_l6 * jets.d3;
            const long double delta_dot_u = delta.dot(site.chart_u);
            const long double s1 = site.weight_e * a1 + a2 * delta_dot_u;
            const long double s2 = site.weight_e * a2 + a3 * delta_dot_u;
            chart_grad += -s1 * delta + a1 * site.chart_u;
            pullback_jets.push_back(
                QuerySiteJet{delta, site.chart_u, a2, s1, s2});

            if (has_residual) {
                const ExtendedVector dx =
                    (position - site.cartesian).cast<long double>();
                const long double q_iso = inv_lp2 * dx.squaredNorm();
                const RadialJetsLD iso =
                    evaluateRadialLD(q_iso, rsf2, Smoothness::Matern52);
                const long double b1 = -2.0L * inv_lp2 * iso.d1;
                const long double b2 = 4.0L * inv_lp4 * iso.d2;
                const long double b3 = -8.0L * inv_lp6 * iso.d3;
                const long double dx_dot_wg = dx.dot(site.cart_wg);
                const long double t1 = site.weight_e * b1 + b2 * dx_dot_wg;
                const long double t2 = site.weight_e * b2 + b3 * dx_dot_wg;
                residual_jets.push_back(
                    QuerySiteJet{dx, site.cart_wg, b2, t1, t2});
            }
        }

        const Eigen::VectorXd chart_grad_d = chart_grad.cast<double>();
        if (!chart_grad_d.allFinite()) {
            return {};
        }

        return [kernel, position, j_q = std::move(j_q),
                pullback_jets = std::move(pullback_jets),
                residual_jets = std::move(residual_jets), chart_grad_d, dof,
                rank, has_residual](const Eigen::VectorXd& direction,
                                    Eigen::VectorXd& action) -> bool {
            if (direction.size() != dof || !direction.allFinite()) {
                return false;
            }
            if (direction.isZero(0.0)) {
                action = Eigen::VectorXd::Zero(dof);
                return true;
            }

            const ExtendedVector dz = (j_q * direction).cast<long double>();
            ExtendedVector h_z = ExtendedVector::Zero(rank);
            for (const auto& site: pullback_jets) {
                const long double delta_dot_dz = site.delta.dot(dz);
                const long double u_dot_dz = site.u.dot(dz);
                h_z +=
                    -site.s1 * dz +
                    (site.s2 * delta_dot_dz - site.a2 * u_dot_dz) * site.delta -
                    (site.a2 * delta_dot_dz) * site.u;
            }

            ExtendedVector result = j_q.transpose().cast<long double>() * h_z;
            Eigen::VectorXd curvature;
            if (!kernel.computeChartCurvatureTerm(position, direction,
                                                  chart_grad_d, curvature)) {
                action.resize(0);
                return false;
            }
            result += curvature.cast<long double>();

            if (has_residual) {
                const ExtendedVector v_ld = direction.cast<long double>();
                for (const auto& rsite: residual_jets) {
                    const long double dx_dot_v = rsite.delta.dot(v_ld);
                    const long double wg_dot_v = rsite.u.dot(v_ld);
                    result += -rsite.s1 * v_ld +
                              (rsite.s2 * dx_dot_v - rsite.a2 * wg_dot_v) *
                                  rsite.delta -
                              (rsite.a2 * dx_dot_v) * rsite.u;
                }
            }

            action = result.cast<double>();
            return action.allFinite();
        };
    };
}

KernelOperator::MeanHessianFunction
SpectralMaternPullbackKernel::prepareMeanHessianVector(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    auto prepare = prepareMeanHessian(training, weights);
    if (!prepare) {
        return {};
    }
    return [prepare = std::move(prepare)](const Eigen::VectorXd& position,
                                          const Eigen::VectorXd& direction,
                                          Eigen::VectorXd& action) -> bool {
        const auto apply = prepare(position);
        return static_cast<bool>(apply) && apply(direction, action);
    };
}

bool SpectralMaternPullbackKernel::meanHessianVector(
    const Coord& training, const Eigen::VectorXd& weights,
    const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
    Eigen::VectorXd& action) const
{
    const Eigen::Index dof = chart_->anchor().size();
    if (derivative_ != Derivative::Value || position.size() != dof ||
        direction.size() != dof || !position.allFinite() ||
        !direction.allFinite()) {
        return false;
    }
    const auto prepare = prepareMeanHessian(training, weights);
    if (!prepare) {
        return false;
    }
    const auto apply = prepare(position);
    return static_cast<bool>(apply) && apply(direction, action);
}

Eigen::VectorXd SpectralMaternPullbackKernel::posteriorMeanGradient(
    const Eigen::VectorXd& position, const Eigen::MatrixXd& train_positions,
    const Eigen::VectorXd& alpha) const
{
    if (derivative_ != Derivative::Value) {
        throw std::logic_error(
            "posteriorMeanGradient requires Derivative::Value");
    }
    const Eigen::Index dof = chart_->anchor().size();
    const Eigen::Index n = train_positions.rows();
    if (position.size() != dof || !position.allFinite()) {
        throw std::invalid_argument(
            "posteriorMeanGradient position has invalid shape or values");
    }
    if (train_positions.cols() != dof || !train_positions.allFinite() ||
        alpha.size() != n * (dof + 1) || !alpha.allFinite()) {
        throw std::invalid_argument(
            "posteriorMeanGradient training positions or alpha have invalid "
            "shape or values");
    }
    if (n == 0) {
        return Eigen::VectorXd::Zero(dof);
    }

    Eigen::VectorXd z_q;
    Eigen::MatrixXd j_q;
    evaluateSinglePoint(position, z_q, j_q);

    const auto points = evaluatePoints(train_positions);
    const long double sf2 = static_cast<long double>(magnitude_variance_);
    const long double inv_l2 = 1.0L / (static_cast<long double>(length_scale_) *
                                       static_cast<long double>(length_scale_));
    const long double inv_l4 = inv_l2 * inv_l2;
    const bool has_residual = (residual_variance_ > 0.0);
    const long double rsf2 = static_cast<long double>(residual_variance_);
    const long double inv_lp2 =
        has_residual
            ? (1.0L / (static_cast<long double>(residual_length_scale_) *
                       static_cast<long double>(residual_length_scale_)))
            : 0.0L;
    const long double inv_lp4 = inv_lp2 * inv_lp2;

    ExtendedVector chart_grad = ExtendedVector::Zero(chart_->rank());
    ExtendedVector res_grad = ExtendedVector::Zero(dof);
    Eigen::VectorXd w_g(dof);

    for (Eigen::Index row = 0; row < n; ++row) {
        const auto& pt = points[static_cast<std::size_t>(row)];
        const long double w_e = static_cast<long double>(alpha(row));
        for (Eigen::Index d = 0; d < dof; ++d) {
            w_g(d) = alpha((d + 1) * n + row);
        }
        const ExtendedVector u_j = (pt.jacobian * w_g).cast<long double>();
        const ExtendedVector delta = (z_q - pt.coordinates).cast<long double>();
        const long double q = inv_l2 * delta.squaredNorm();
        const RadialJetsLD jets = evaluateRadialLD(q, sf2, smoothness_);
        const long double a1 = -2.0L * inv_l2 * jets.d1;
        const long double a2 = 4.0L * inv_l4 * jets.d2;
        const long double s1 = w_e * a1 + a2 * delta.dot(u_j);
        chart_grad += -s1 * delta + a1 * u_j;

        if (has_residual) {
            const ExtendedVector wg_ld = w_g.cast<long double>();
            const ExtendedVector dx =
                (position - pt.cartesian).cast<long double>();
            const long double q_iso = inv_lp2 * dx.squaredNorm();
            const RadialJetsLD iso =
                evaluateRadialLD(q_iso, rsf2, Smoothness::Matern52);
            const long double b1 = -2.0L * inv_lp2 * iso.d1;
            const long double b2 = 4.0L * inv_lp4 * iso.d2;
            const long double t1 = w_e * b1 + b2 * dx.dot(wg_ld);
            res_grad += -t1 * dx + b1 * wg_ld;
        }
    }

    const ExtendedVector cart_grad =
        j_q.transpose().cast<long double>() * chart_grad + res_grad;
    return cart_grad.cast<double>();
}

Eigen::VectorXd SpectralMaternPullbackKernel::riemannianMeanHessianVector(
    const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
    const Eigen::MatrixXd& train_positions, const Eigen::VectorXd& alpha,
    double damping, bool remove_translation) const
{
    if (derivative_ != Derivative::Value) {
        throw std::logic_error(
            "riemannianMeanHessianVector requires Derivative::Value");
    }
    const Eigen::Index dof = chart_->anchor().size();
    const Eigen::Index n = train_positions.rows();
    if (position.size() != dof || !position.allFinite() ||
        direction.size() != dof || !direction.allFinite()) {
        throw std::invalid_argument(
            "riemannianMeanHessianVector position or direction has invalid "
            "shape or values");
    }
    if (train_positions.cols() != dof || !train_positions.allFinite() ||
        alpha.size() != n * (dof + 1) || !alpha.allFinite()) {
        throw std::invalid_argument(
            "riemannianMeanHessianVector training positions or alpha have "
            "invalid shape or values");
    }
    requireNonNegativeFinite(damping, "riemannian pullback metric damping");

#ifdef GPR_HAS_RGDESC
    const auto* rgdesc_chart =
        dynamic_cast<const RgdescPullbackChart*>(chart_.get());
    if (rgdesc_chart == nullptr || !rgdesc_chart->supportsSecondOrder()) {
        throw std::runtime_error(
            "riemannianMeanHessianVector requires an RgdescPullbackChart with "
            "second-order rgdesc support");
    }
    const Eigen::VectorXd v_horiz =
        rgdesc_chart->projectHorizontal(direction, remove_translation);
    if (n == 0 || v_horiz.isZero(0.0)) {
        return Eigen::VectorXd::Zero(dof);
    }

    // Single fused pass over training sites to compute both exact Euclidean
    // posterior gradient and exact Euclidean posterior HVP along `v_horiz` at
    // `position`.
    Eigen::VectorXd z_q;
    Eigen::MatrixXd j_q;
    evaluateSinglePoint(position, z_q, j_q);

    const auto points = evaluatePoints(train_positions);
    const Eigen::Index rank = chart_->rank();
    const long double sf2 = static_cast<long double>(magnitude_variance_);
    const long double inv_l2 = 1.0L / (static_cast<long double>(length_scale_) *
                                       static_cast<long double>(length_scale_));
    const long double inv_l4 = inv_l2 * inv_l2;
    const long double inv_l6 = inv_l4 * inv_l2;
    const bool has_residual = (residual_variance_ > 0.0);
    const long double rsf2 = static_cast<long double>(residual_variance_);
    const long double inv_lp2 =
        has_residual
            ? (1.0L / (static_cast<long double>(residual_length_scale_) *
                       static_cast<long double>(residual_length_scale_)))
            : 0.0L;
    const long double inv_lp4 = inv_lp2 * inv_lp2;
    const long double inv_lp6 = inv_lp4 * inv_lp2;

    const ExtendedVector dz = (j_q * v_horiz).cast<long double>();
    const ExtendedVector v_ld = v_horiz.cast<long double>();
    ExtendedVector chart_grad = ExtendedVector::Zero(rank);
    ExtendedVector chart_hvp = ExtendedVector::Zero(rank);
    ExtendedVector res_grad = ExtendedVector::Zero(dof);
    ExtendedVector res_hvp = ExtendedVector::Zero(dof);
    Eigen::VectorXd w_g(dof);

    for (Eigen::Index row = 0; row < n; ++row) {
        const auto& pt = points[static_cast<std::size_t>(row)];
        const long double w_e = static_cast<long double>(alpha(row));
        for (Eigen::Index d = 0; d < dof; ++d) {
            w_g(d) = alpha((d + 1) * n + row);
        }

        const ExtendedVector u_j = (pt.jacobian * w_g).cast<long double>();
        const ExtendedVector delta = (z_q - pt.coordinates).cast<long double>();
        const long double q = inv_l2 * delta.squaredNorm();
        const RadialJetsLD jets = evaluateRadialLD(q, sf2, smoothness_);
        const long double a1 = -2.0L * inv_l2 * jets.d1;
        const long double a2 = 4.0L * inv_l4 * jets.d2;
        const long double a3 = -8.0L * inv_l6 * jets.d3;
        const long double delta_dot_u = delta.dot(u_j);
        const long double s1 = w_e * a1 + a2 * delta_dot_u;
        const long double s2 = w_e * a2 + a3 * delta_dot_u;
        const long double delta_dot_dz = delta.dot(dz);
        const long double u_dot_dz = u_j.dot(dz);

        chart_grad += -s1 * delta + a1 * u_j;
        chart_hvp += -s1 * dz + (s2 * delta_dot_dz - a2 * u_dot_dz) * delta -
                     (a2 * delta_dot_dz) * u_j;

        if (has_residual) {
            const ExtendedVector wg_ld = w_g.cast<long double>();
            const ExtendedVector dx =
                (position - pt.cartesian).cast<long double>();
            const long double q_iso = inv_lp2 * dx.squaredNorm();
            const RadialJetsLD iso =
                evaluateRadialLD(q_iso, rsf2, Smoothness::Matern52);
            const long double b1 = -2.0L * inv_lp2 * iso.d1;
            const long double b2 = 4.0L * inv_lp4 * iso.d2;
            const long double b3 = -8.0L * inv_lp6 * iso.d3;
            const long double dx_dot_wg = dx.dot(wg_ld);
            const long double t1 = w_e * b1 + b2 * dx_dot_wg;
            const long double t2 = w_e * b2 + b3 * dx_dot_wg;
            const long double dx_dot_v = dx.dot(v_ld);
            const long double wg_dot_v = wg_ld.dot(v_ld);

            res_grad += -t1 * dx + b1 * wg_ld;
            res_hvp += -t1 * v_ld + (t2 * dx_dot_v - b2 * wg_dot_v) * dx -
                       (b2 * dx_dot_v) * wg_ld;
        }
    }

    const Eigen::VectorXd chart_grad_d = chart_grad.cast<double>();
    const Eigen::VectorXd euclid_grad =
        (j_q.transpose().cast<long double>() * chart_grad + res_grad)
            .cast<double>();
    const Eigen::VectorXd raw_weight = chart_grad_d / chart_scale_;
    const Eigen::VectorXd curvature =
        rgdesc_chart->weightedHessianVector(position, v_horiz, raw_weight);
    const Eigen::VectorXd euclid_hvp =
        (j_q.transpose().cast<long double>() * chart_hvp +
         curvature.cast<long double>() + res_hvp)
            .cast<double>();

    return rgdesc_chart->riemannianHessianVector(position, euclid_grad,
                                                 euclid_hvp, v_horiz, damping,
                                                 remove_translation);
#else
    (void)remove_translation;
    throw std::runtime_error(
        "riemannianMeanHessianVector requires gpridge built with "
        "GPR_HAS_RGDESC (rgdesc >= 0.2.0)");
#endif
}

Eigen::MatrixXd SpectralMaternPullbackKernel::jointEnergyForceCovariance(
    const Eigen::MatrixXd& positions) const
{
    Eigen::MatrixXd cov = jointEnergyGradientCovariance(positions);
    const Eigen::Index n = positions.rows();
    if (cov.rows() > n) {
        // Flip signs of E-F and F-E off-diagonal blocks (F = -G).
        cov.topRightCorner(n, cov.cols() - n) *= kForceSign;
        cov.bottomLeftCorner(cov.rows() - n, n) *= kForceSign;
    }
    return cov;
}

Eigen::MatrixXd SpectralMaternPullbackKernel::assemblePreparedJoint(
    const PreparedPullbackJoint& prepared, Derivative derivative,
    double ef_sign) const
{
    validatePrepared(prepared);
    const Eigen::Index n = prepared.n;
    const Eigen::Index dim = prepared.dim;
    const Eigen::Index m = (1 + dim) * n;

    Eigen::MatrixXd cov = Eigen::MatrixXd::Zero(m, m);
    if (n == 0) {
        return cov;
    }

    const bool want_pullback =
        (derivative == Derivative::Value ||
         derivative == Derivative::LogMagnitudeVariance ||
         derivative == Derivative::LogLengthScale);
    const bool want_residual =
        (residual_variance_ > 0.0) &&
        (derivative == Derivative::Value ||
         derivative == Derivative::LogResidualVariance ||
         derivative == Derivative::LogResidualLengthScale);
    if (!want_pullback && !want_residual) {
        return cov;
    }

    const double inv_l2 = 1.0 / (length_scale_ * length_scale_);
    const double inv_l4 = inv_l2 * inv_l2;
    const double inv_lp2 =
        want_residual
            ? (1.0 / (residual_length_scale_ * residual_length_scale_))
            : 0.0;
    const double inv_lp4 = inv_lp2 * inv_lp2;

    Eigen::MatrixXd outer_buf(dim, dim);
    Eigen::RowVectorXd eg(dim);
    Eigen::VectorXd ge(dim);
    Eigen::MatrixXd gg(dim, dim);

    for (const auto& pair: prepared.pairs) {
        const Eigen::Index i = pair.i;
        const Eigen::Index j = pair.j;
        const bool is_diag = (i == j);

        double ee = 0.0;
        eg.setZero();
        ge.setZero();
        gg.setZero();

        if (want_pullback) {
            const double q = is_diag ? 0.0 : (inv_l2 * pair.desc_dist2);
            const RadialJets jets =
                evaluateRadial(q, magnitude_variance_, smoothness_);
            if (derivative != Derivative::LogLengthScale) {
                ee += jets.value;
                if (!is_diag) {
                    outer_buf.noalias() =
                        pair.left_proj * pair.right_proj.transpose();
                    eg +=
                        (-2.0 * inv_l2 * jets.d1) * pair.right_proj.transpose();
                    ge += (2.0 * inv_l2 * jets.d1) * pair.left_proj;
                    gg += (-4.0 * inv_l4 * jets.d2) * outer_buf;
                }
                gg += (-2.0 * inv_l2 * jets.d1) * pair.jac_gram;
            } else {
                const double c1 = jets.d1 + q * jets.d2;
                ee += -2.0 * q * jets.d1;
                if (!is_diag) {
                    outer_buf.noalias() =
                        pair.left_proj * pair.right_proj.transpose();
                    eg += (4.0 * inv_l2 * c1) * pair.right_proj.transpose();
                    ge += (-4.0 * inv_l2 * c1) * pair.left_proj;
                    gg += (8.0 * inv_l4 * (2.0 * jets.d2 + jets.q_d3)) *
                          outer_buf;
                }
                gg += (4.0 * inv_l2 * c1) * pair.jac_gram;
            }
        }

        if (want_residual) {
            const double q_iso = is_diag ? 0.0 : (inv_lp2 * pair.cart_dist2);
            const RadialJets iso_jets =
                evaluateRadial(q_iso, residual_variance_, Smoothness::Matern52);
            if (derivative != Derivative::LogResidualLengthScale) {
                ee += iso_jets.value;
                if (!is_diag) {
                    outer_buf.noalias() =
                        pair.cart_dx * pair.cart_dx.transpose();
                    eg += (-2.0 * inv_lp2 * iso_jets.d1) *
                          pair.cart_dx.transpose();
                    ge += (2.0 * inv_lp2 * iso_jets.d1) * pair.cart_dx;
                    gg += (-4.0 * inv_lp4 * iso_jets.d2) * outer_buf;
                }
                gg.diagonal().array() += -2.0 * inv_lp2 * iso_jets.d1;
            } else {
                const double ic1 = iso_jets.d1 + q_iso * iso_jets.d2;
                ee += -2.0 * q_iso * iso_jets.d1;
                if (!is_diag) {
                    outer_buf.noalias() =
                        pair.cart_dx * pair.cart_dx.transpose();
                    eg += (4.0 * inv_lp2 * ic1) * pair.cart_dx.transpose();
                    ge += (-4.0 * inv_lp2 * ic1) * pair.cart_dx;
                    gg +=
                        (8.0 * inv_lp4 * (2.0 * iso_jets.d2 + iso_jets.q_d3)) *
                        outer_buf;
                }
                gg.diagonal().array() += 4.0 * inv_lp2 * ic1;
            }
        }

        scatterSymmetricPairBlock(cov, n, dim, i, j, ee, eg, ge, gg, ef_sign);
    }

    return cov;
}

Eigen::MatrixXd SpectralMaternPullbackKernel::jointEnergyGradientCovariance(
    const PreparedPullbackJoint& prepared, Derivative derivative) const
{
    return assemblePreparedJoint(prepared, derivative, kGradientSign);
}

Eigen::MatrixXd SpectralMaternPullbackKernel::jointEnergyForceCovariance(
    const PreparedPullbackJoint& prepared, Derivative derivative) const
{
    return assemblePreparedJoint(prepared, derivative, kForceSign);
}

SpectralMaternPullbackKernel::JointCovarianceAndDerivatives
SpectralMaternPullbackKernel::jointEnergyForceCovarianceAndDerivatives(
    const PreparedPullbackJoint& prepared) const
{
    validatePrepared(prepared);
    const Eigen::Index n = prepared.n;
    const Eigen::Index dim = prepared.dim;
    const Eigen::Index m = (1 + dim) * n;

    JointCovarianceAndDerivatives out;
    out.value = Eigen::MatrixXd::Zero(m, m);
    out.d_log_sf2 = Eigen::MatrixXd::Zero(m, m);
    out.d_log_ell = Eigen::MatrixXd::Zero(m, m);
    out.d_log_residual_sf2 = Eigen::MatrixXd::Zero(m, m);
    out.d_log_residual_ell = Eigen::MatrixXd::Zero(m, m);
    if (n == 0) {
        return out;
    }

    const double inv_l2 = 1.0 / (length_scale_ * length_scale_);
    const double inv_l4 = inv_l2 * inv_l2;
    const bool has_residual = (residual_variance_ > 0.0);
    const double inv_lp2 =
        has_residual ? (1.0 / (residual_length_scale_ * residual_length_scale_))
                     : 0.0;
    const double inv_lp4 = inv_lp2 * inv_lp2;

    // Pre-allocate pair scratch buffers outside the loop (zero inner-loop heap
    // allocations).
    Eigen::MatrixXd outer_lr(dim, dim);
    Eigen::MatrixXd outer_x(dim, dim);
    Eigen::RowVectorXd eg_pb(dim);
    Eigen::VectorXd ge_pb(dim);
    Eigen::MatrixXd gg_pb(dim, dim);
    Eigen::RowVectorXd eg_dl(dim);
    Eigen::VectorXd ge_dl(dim);
    Eigen::MatrixXd gg_dl(dim, dim);
    Eigen::RowVectorXd eg_res(dim);
    Eigen::VectorXd ge_res(dim);
    Eigen::MatrixXd gg_res(dim, dim);
    Eigen::RowVectorXd eg_drl(dim);
    Eigen::VectorXd ge_drl(dim);
    Eigen::MatrixXd gg_drl(dim, dim);
    Eigen::RowVectorXd eg_val(dim);
    Eigen::VectorXd ge_val(dim);
    Eigen::MatrixXd gg_val(dim, dim);

    for (const auto& pair: prepared.pairs) {
        const Eigen::Index i = pair.i;
        const Eigen::Index j = pair.j;
        const bool is_diag = (i == j);

        // 1. Pullback radial jets (single std::exp for off-diagonal, 0 for
        //    diagonal) shared across value, d_log_sf2, and d_log_ell.
        const double q = is_diag ? 0.0 : (inv_l2 * pair.desc_dist2);
        const RadialJets jets =
            evaluateRadial(q, magnitude_variance_, smoothness_);

        const double pb_ee = jets.value;
        const double pb_eg_coeff = -2.0 * inv_l2 * jets.d1;
        const double pb_ge_coeff = 2.0 * inv_l2 * jets.d1;
        const double pb_outer_coeff = -4.0 * inv_l4 * jets.d2;
        const double pb_gram_coeff = -2.0 * inv_l2 * jets.d1;

        const double c1 = jets.d1 + q * jets.d2;
        const double dl_ee = -2.0 * q * jets.d1;
        const double dl_eg_coeff = 4.0 * inv_l2 * c1;
        const double dl_ge_coeff = -4.0 * inv_l2 * c1;
        const double dl_outer_coeff =
            8.0 * inv_l4 * (2.0 * jets.d2 + jets.q_d3);
        const double dl_gram_coeff = 4.0 * inv_l2 * c1;

        if (is_diag) {
            eg_pb.setZero();
            ge_pb.setZero();
            eg_dl.setZero();
            ge_dl.setZero();
            gg_pb = pb_gram_coeff * pair.jac_gram;
            gg_dl = dl_gram_coeff * pair.jac_gram;
        } else {
            outer_lr.noalias() = pair.left_proj * pair.right_proj.transpose();
            eg_pb = pb_eg_coeff * pair.right_proj.transpose();
            ge_pb = pb_ge_coeff * pair.left_proj;
            gg_pb = pb_outer_coeff * outer_lr + pb_gram_coeff * pair.jac_gram;

            eg_dl = dl_eg_coeff * pair.right_proj.transpose();
            ge_dl = dl_ge_coeff * pair.left_proj;
            gg_dl = dl_outer_coeff * outer_lr + dl_gram_coeff * pair.jac_gram;
        }

        // 2. Isotropic Matern-5/2 nullspace residual (single std::exp for
        //    off-diagonal, 0 for diagonal) shared across value,
        //    d_log_residual_sf2, and d_log_residual_ell.
        if (has_residual) {
            const double q_iso = is_diag ? 0.0 : (inv_lp2 * pair.cart_dist2);
            const RadialJets iso_jets =
                evaluateRadial(q_iso, residual_variance_, Smoothness::Matern52);

            const double res_ee = iso_jets.value;
            const double res_eg_coeff = -2.0 * inv_lp2 * iso_jets.d1;
            const double res_ge_coeff = 2.0 * inv_lp2 * iso_jets.d1;
            const double res_outer_coeff = -4.0 * inv_lp4 * iso_jets.d2;
            const double res_diag_coeff = -2.0 * inv_lp2 * iso_jets.d1;

            const double ic1 = iso_jets.d1 + q_iso * iso_jets.d2;
            const double drl_ee = -2.0 * q_iso * iso_jets.d1;
            const double drl_eg_coeff = 4.0 * inv_lp2 * ic1;
            const double drl_ge_coeff = -4.0 * inv_lp2 * ic1;
            const double drl_outer_coeff =
                8.0 * inv_lp4 * (2.0 * iso_jets.d2 + iso_jets.q_d3);
            const double drl_diag_coeff = 4.0 * inv_lp2 * ic1;

            if (is_diag) {
                eg_res.setZero();
                ge_res.setZero();
                eg_drl.setZero();
                ge_drl.setZero();
                gg_res.setZero();
                gg_res.diagonal().setConstant(res_diag_coeff);
                gg_drl.setZero();
                gg_drl.diagonal().setConstant(drl_diag_coeff);
            } else {
                outer_x.noalias() = pair.cart_dx * pair.cart_dx.transpose();
                eg_res = res_eg_coeff * pair.cart_dx.transpose();
                ge_res = res_ge_coeff * pair.cart_dx;
                gg_res = res_outer_coeff * outer_x;
                gg_res.diagonal().array() += res_diag_coeff;

                eg_drl = drl_eg_coeff * pair.cart_dx.transpose();
                ge_drl = drl_ge_coeff * pair.cart_dx;
                gg_drl = drl_outer_coeff * outer_x;
                gg_drl.diagonal().array() += drl_diag_coeff;
            }

            const double val_ee = pb_ee + res_ee;
            eg_val = eg_pb + eg_res;
            ge_val = ge_pb + ge_res;
            gg_val = gg_pb + gg_res;

            scatterSymmetricPairBlock(out.value, n, dim, i, j, val_ee, eg_val,
                                      ge_val, gg_val, kForceSign);
            scatterSymmetricPairBlock(out.d_log_sf2, n, dim, i, j, pb_ee, eg_pb,
                                      ge_pb, gg_pb, kForceSign);
            scatterSymmetricPairBlock(out.d_log_ell, n, dim, i, j, dl_ee, eg_dl,
                                      ge_dl, gg_dl, kForceSign);
            scatterSymmetricPairBlock(out.d_log_residual_sf2, n, dim, i, j,
                                      res_ee, eg_res, ge_res, gg_res,
                                      kForceSign);
            scatterSymmetricPairBlock(out.d_log_residual_ell, n, dim, i, j,
                                      drl_ee, eg_drl, ge_drl, gg_drl,
                                      kForceSign);
        } else {
            scatterSymmetricPairBlock(out.value, n, dim, i, j, pb_ee, eg_pb,
                                      ge_pb, gg_pb, kForceSign);
            scatterSymmetricPairBlock(out.d_log_ell, n, dim, i, j, dl_ee, eg_dl,
                                      ge_dl, gg_dl, kForceSign);
        }
    }

    if (!has_residual) {
        out.d_log_sf2 = out.value;
    }

    return out;
}

SpectralMaternPullbackKernel::NlmlEvaluation
SpectralMaternPullbackKernel::evaluateNlmlAndGradient(
    const PreparedPullbackJoint& prepared,
    const Eigen::VectorXd& targets_energy_force, double energy_noise_var,
    double force_noise_var) const
{
    validatePrepared(prepared);
    requireNonNegativeFinite(energy_noise_var, "energy noise variance");
    requireNonNegativeFinite(force_noise_var, "force noise variance");

    const Eigen::Index n = prepared.n;
    const Eigen::Index dim = prepared.dim;
    const Eigen::Index m = (1 + dim) * n;
    if (targets_energy_force.size() != m || !targets_energy_force.allFinite()) {
        throw std::invalid_argument(
            "evaluateNlmlAndGradient targets have invalid size or non-finite "
            "entries");
    }
    if (m == 0) {
        return NlmlEvaluation{0.0, Eigen::Vector4d::Zero(), 0.0, true};
    }

    JointCovarianceAndDerivatives joint =
        jointEnergyForceCovarianceAndDerivatives(prepared);
    Eigen::MatrixXd& k_y = joint.value;
    k_y.diagonal().head(n).array() += energy_noise_var;
    if (m > n) {
        k_y.diagonal().tail(m - n).array() += force_noise_var;
    }

    const Eigen::LLT<Eigen::MatrixXd> llt(k_y);
    if (llt.info() != Eigen::Success) {
        return NlmlEvaluation{};
    }

    const auto& l_mat = llt.matrixLLT();
    const auto diag = l_mat.diagonal();
    if (!(diag.array() > 0.0).all() || !diag.allFinite()) {
        return NlmlEvaluation{};
    }

    const double log_det = 2.0 * diag.array().log().sum();
    const auto lower = l_mat.triangularView<Eigen::Lower>();

    // Solve L v = y => data_fit = ||v||_2^2 = y^T K_y^{-1} y,
    // then L^T alpha = v => alpha = K_y^{-1} y.
    Eigen::VectorXd alpha = targets_energy_force;
    lower.solveInPlace(alpha);
    const double data_fit = alpha.squaredNorm();
    l_mat.transpose().triangularView<Eigen::Upper>().solveInPlace(alpha);

    const double log_two_pi = std::log(2.0 * std::numbers::pi_v<double>);
    const double nlml =
        0.5 * (data_fit + log_det + static_cast<double>(m) * log_two_pi);
    if (!std::isfinite(nlml) || !alpha.allFinite()) {
        return NlmlEvaluation{};
    }

    // Form W = K_y^{-1} - alpha alpha^T once via a single lower triangular
    // inversion L^{-1} and symmetric product L^{-T} L^{-1} (zero redundant
    // solves across the 4 hyperparameters).
    Eigen::MatrixXd inv_l = Eigen::MatrixXd::Identity(m, m);
    lower.solveInPlace(inv_l);
    Eigen::MatrixXd w(m, m);
    w.noalias() = inv_l.transpose() * inv_l;
    w.noalias() -= alpha * alpha.transpose();

    Eigen::Vector4d grad = Eigen::Vector4d::Zero();
    grad(0) = 0.5 * w.cwiseProduct(joint.d_log_sf2).sum();
    grad(1) = 0.5 * w.cwiseProduct(joint.d_log_ell).sum();
    if (residual_variance_ > 0.0) {
        grad(2) = 0.5 * w.cwiseProduct(joint.d_log_residual_sf2).sum();
        grad(3) = 0.5 * w.cwiseProduct(joint.d_log_residual_ell).sum();
    }
    if (!grad.allFinite()) {
        return NlmlEvaluation{};
    }

    return NlmlEvaluation{nlml, grad, log_det, true};
}

SpectralMaternPullbackKernel::HyperparameterOptimizationResult
SpectralMaternPullbackKernel::optimizeHyperparameters(
    const PreparedPullbackJoint& prepared, const Eigen::VectorXd& targets,
    double energy_noise_var, double force_noise_var) const
{
    return optimizeHyperparameters(prepared, targets, energy_noise_var,
                                   force_noise_var,
                                   HyperparameterOptimizationConfig{});
}

SpectralMaternPullbackKernel::HyperparameterOptimizationResult
SpectralMaternPullbackKernel::optimizeHyperparameters(
    const PreparedPullbackJoint& prepared, const Eigen::VectorXd& targets,
    double energy_noise_var, double force_noise_var,
    const HyperparameterOptimizationConfig& cfg) const
{
    validatePrepared(prepared);
    requireNonNegativeFinite(energy_noise_var, "energy noise variance");
    requireNonNegativeFinite(force_noise_var, "force noise variance");
    if (cfg.max_iterations < 0) {
        throw std::invalid_argument(
            "optimizeHyperparameters max_iterations must be non-negative");
    }
    if (cfg.lbfgs_memory < 1) {
        throw std::invalid_argument(
            "optimizeHyperparameters lbfgs_memory must be at least 1");
    }
    if (!std::isfinite(cfg.grad_inf_tol) ||
        !std::isfinite(cfg.relative_nlml_tol)) {
        throw std::invalid_argument(
            "optimizeHyperparameters tolerances must be finite");
    }

    const Eigen::Index n = prepared.n;
    const Eigen::Index dim = prepared.dim;
    const Eigen::Index m_obs = (1 + dim) * n;
    if (targets.size() != m_obs || !targets.allFinite()) {
        throw std::invalid_argument(
            "optimizeHyperparameters targets have invalid size or non-finite "
            "entries");
    }

    const Hyperparameters current_hp{magnitude_variance_, length_scale_,
                                     residual_variance_,
                                     residual_length_scale_};
    if (m_obs == 0) {
        return HyperparameterOptimizationResult{current_hp, 0.0, 0.0, 0.0,
                                                0,          0,   true};
    }

    Hyperparameters init_hp =
        cfg.auto_initialize_from_data
            ? dataDrivenInitialHyperparameters(prepared, targets, smoothness_,
                                               current_hp)
            : current_hp;
    if (!(init_hp.residual_variance > 0.0)) {
        const double oas_var = oasResidualVariance(
            prepared, init_hp.magnitude_variance, init_hp.length_scale,
            init_hp.residual_length_scale, smoothness_);
        init_hp.residual_variance =
            (oas_var > 0.0 && std::isfinite(oas_var))
                ? oas_var
                : (kMachEps * init_hp.magnitude_variance);
    }

    const Eigen::Index opt_dim = cfg.optimize_residual ? 4 : 2;
    Eigen::VectorXd theta(opt_dim);
    theta(0) = std::log(init_hp.magnitude_variance);
    theta(1) = std::log(init_hp.length_scale);
    if (cfg.optimize_residual) {
        theta(2) = std::log(init_hp.residual_variance);
        theta(3) = std::log(init_hp.residual_length_scale);
    }

    const double fixed_rsf2 = init_hp.residual_variance;
    const double fixed_rell = init_hp.residual_length_scale;
    const double max_log_bound = maxLogHyperparameterBound();
    const double grad_tol =
        (cfg.grad_inf_tol > 0.0) ? cfg.grad_inf_tol : std::cbrt(kMachEps);
    const double rel_nlml_tol = (cfg.relative_nlml_tol > 0.0)
                                    ? cfg.relative_nlml_tol
                                    : (16.0 * kMachEps);

    struct EvalPoint {
        double nlml = std::numeric_limits<double>::infinity();
        Eigen::VectorXd grad;
        Hyperparameters hp;
        bool spd = false;
    };

    int func_evals = 0;
    auto eval_at = [&](const Eigen::VectorXd& log_params) -> EvalPoint {
        if (!log_params.allFinite() ||
            log_params.cwiseAbs().maxCoeff() > max_log_bound) {
            return EvalPoint{};
        }
        Hyperparameters hp;
        hp.magnitude_variance = std::exp(log_params(0));
        hp.length_scale = std::exp(log_params(1));
        if (cfg.optimize_residual) {
            hp.residual_variance = std::exp(log_params(2));
            hp.residual_length_scale = std::exp(log_params(3));
        } else {
            hp.residual_variance = fixed_rsf2;
            hp.residual_length_scale = fixed_rell;
        }
        if (!(hp.magnitude_variance > 0.0) || !(hp.length_scale > 0.0) ||
            !(hp.residual_length_scale > 0.0) ||
            !(hp.residual_variance >= 0.0) ||
            !std::isfinite(hp.magnitude_variance) ||
            !std::isfinite(hp.length_scale) ||
            !std::isfinite(hp.residual_variance) ||
            !std::isfinite(hp.residual_length_scale)) {
            return EvalPoint{};
        }
        ++func_evals;
        const NlmlEvaluation ev =
            withHyperparameters(hp).evaluateNlmlAndGradient(
                prepared, targets, energy_noise_var, force_noise_var);
        if (!ev.spd || !std::isfinite(ev.nlml) || !ev.grad.allFinite()) {
            return EvalPoint{};
        }
        return EvalPoint{ev.nlml, ev.grad.head(opt_dim), hp, true};
    };

    EvalPoint cur = eval_at(theta);
    if (!cur.spd) {
        return HyperparameterOptimizationResult{
            init_hp,
            std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity(),
            0,
            func_evals,
            false};
    }

    const double initial_nlml = cur.nlml;
    double g_inf = cur.grad.lpNorm<Eigen::Infinity>();
    if (g_inf <= grad_tol) {
        return HyperparameterOptimizationResult{
            cur.hp, initial_nlml, cur.nlml, g_inf, 0, func_evals, true};
    }

    struct LbfgsPair {
        Eigen::VectorXd s;
        Eigen::VectorXd y;
        double rho = 0.0;
    };
    struct LinePoint {
        Eigen::VectorXd theta;
        EvalPoint eval;
    };

    std::deque<LbfgsPair> history;

    // Safeguarded Armijo-Wolfe zoom (Nocedal & Wright Algorithm 3.6) with
    // clean rejection of non-SPD / out-of-range trial steps.
    auto zoom_bracket =
        [&](const Eigen::VectorXd& dir, double f0, double dg0, double a_lo,
            double f_lo, double dg_lo, double a_hi, double f_hi, double dg_hi,
            bool hi_valid, LinePoint& best_armijo,
            bool& has_best_armijo) -> std::pair<bool, LinePoint> {
        for (int z = 0; z < kBinary64Digits; ++z) {
            const double width = std::abs(a_hi - a_lo);
            const double scale =
                std::max(1.0, std::max(std::abs(a_lo), std::abs(a_hi)));
            if (width <= kMachEps * scale) {
                break;
            }
            double a_j = 0.5 * (a_lo + a_hi);
            if (hi_valid && std::isfinite(f_hi) && std::isfinite(dg_hi)) {
                // Safeguarded cubic Hermite interpolation (Nocedal & Wright
                // Eq. 3.59).
                const bool lo_left = (a_lo < a_hi);
                const double x1 = lo_left ? a_lo : a_hi;
                const double f1 = lo_left ? f_lo : f_hi;
                const double g1 = lo_left ? dg_lo : dg_hi;
                const double x2 = lo_left ? a_hi : a_lo;
                const double f2 = lo_left ? f_hi : f_lo;
                const double g2 = lo_left ? dg_hi : dg_lo;
                const double dx = x2 - x1;
                if (dx > 0.0) {
                    const double d1 = g1 + g2 - 3.0 * (f1 - f2) / (x1 - x2);
                    const double disc = d1 * d1 - g1 * g2;
                    if (disc >= 0.0 && std::isfinite(disc)) {
                        const double d2 = std::sqrt(disc);
                        const double denom = g2 - g1 + 2.0 * d2;
                        if (std::abs(denom) > kMachEps) {
                            const double cand =
                                x2 - dx * (g2 + d2 - d1) / denom;
                            const double pad = kCubicZoomPad * dx;
                            if (std::isfinite(cand) && cand > x1 + pad &&
                                cand < x2 - pad) {
                                a_j = cand;
                            }
                        }
                    }
                }
            }

            const Eigen::VectorXd trial_theta = theta + a_j * dir;
            const EvalPoint trial = eval_at(trial_theta);
            if (!trial.spd) {
                a_hi = a_j;
                hi_valid = false;
                continue;
            }

            const double f_j = trial.nlml;
            const double dg_j = trial.grad.dot(dir);
            const bool armijo = (f_j <= f0 + kWolfeC1 * a_j * dg0);
            if (armijo && (!has_best_armijo || f_j < best_armijo.eval.nlml)) {
                best_armijo = LinePoint{trial_theta, trial};
                has_best_armijo = true;
            }

            if (!armijo || f_j >= f_lo) {
                a_hi = a_j;
                f_hi = f_j;
                dg_hi = dg_j;
                hi_valid = true;
            } else {
                if (std::abs(dg_j) <= -kWolfeC2 * dg0) {
                    return {true, LinePoint{trial_theta, trial}};
                }
                if (dg_j * (a_hi - a_lo) >= 0.0) {
                    a_hi = a_lo;
                    f_hi = f_lo;
                    dg_hi = dg_lo;
                    hi_valid = true;
                }
                a_lo = a_j;
                f_lo = f_j;
                dg_lo = dg_j;
            }
        }
        if (has_best_armijo) {
            return {true, best_armijo};
        }
        return {false, LinePoint{}};
    };

    // Armijo-Wolfe bracketing line search (Nocedal & Wright Algorithm 3.5) with
    // per-trial |dtheta_i| <= kMaxStepLog clamping.
    auto run_line_search =
        [&](const Eigen::VectorXd& dir, double dg0,
            bool use_unit_newton_step) -> std::pair<bool, LinePoint> {
        const double p_inf = dir.lpNorm<Eigen::Infinity>();
        if (!(p_inf > 0.0) || !(dg0 < 0.0)) {
            return {false, LinePoint{}};
        }
        const double alpha_max = kMaxStepLog / p_inf;
        double alpha_prev = 0.0;
        double f_prev = cur.nlml;
        double dg_prev = dg0;
        double alpha = use_unit_newton_step
                           ? std::min(1.0, alpha_max)
                           : std::min(alpha_max, std::min(1.0, 1.0 / p_inf));

        LinePoint best_armijo{};
        bool has_best_armijo = false;

        for (int ls = 0; ls < kBinary64Digits; ++ls) {
            const Eigen::VectorXd trial_theta = theta + alpha * dir;
            const EvalPoint trial = eval_at(trial_theta);
            if (!trial.spd) {
                return zoom_bracket(dir, cur.nlml, dg0, alpha_prev, f_prev,
                                    dg_prev, alpha,
                                    std::numeric_limits<double>::infinity(),
                                    std::numeric_limits<double>::quiet_NaN(),
                                    false, best_armijo, has_best_armijo);
            }
            const double f_a = trial.nlml;
            const double dg_a = trial.grad.dot(dir);
            const bool armijo = (f_a <= cur.nlml + kWolfeC1 * alpha * dg0);
            if (armijo && (!has_best_armijo || f_a < best_armijo.eval.nlml)) {
                best_armijo = LinePoint{trial_theta, trial};
                has_best_armijo = true;
            }

            if (!armijo || (ls > 0 && f_a >= f_prev)) {
                return zoom_bracket(dir, cur.nlml, dg0, alpha_prev, f_prev,
                                    dg_prev, alpha, f_a, dg_a, true,
                                    best_armijo, has_best_armijo);
            }
            if (std::abs(dg_a) <= -kWolfeC2 * dg0) {
                return {true, LinePoint{trial_theta, trial}};
            }
            if (dg_a >= 0.0) {
                return zoom_bracket(dir, cur.nlml, dg0, alpha, f_a, dg_a,
                                    alpha_prev, f_prev, dg_prev, true,
                                    best_armijo, has_best_armijo);
            }
            if (alpha >= alpha_max * (1.0 - 4.0 * kMachEps)) {
                return {true, LinePoint{trial_theta, trial}};
            }
            alpha_prev = alpha;
            f_prev = f_a;
            dg_prev = dg_a;
            alpha = std::min(alpha_max, 2.0 * alpha);
        }
        if (has_best_armijo) {
            return {true, best_armijo};
        }
        return {false, LinePoint{}};
    };

    int iterations = 0;
    bool converged = false;

    for (int iter = 0; iter < cfg.max_iterations; ++iter) {
        // Two-loop L-BFGS recursion (Nocedal & Wright Algorithm 7.4).
        Eigen::VectorXd p;
        bool used_lbfgs = !history.empty();
        if (!used_lbfgs) {
            p = -cur.grad;
        } else {
            Eigen::VectorXd q_vec = cur.grad;
            const std::size_t h_len = history.size();
            std::vector<double> alpha_hist(h_len, 0.0);
            for (std::size_t idx = h_len; idx-- > 0;) {
                alpha_hist[idx] = history[idx].rho * history[idx].s.dot(q_vec);
                q_vec.noalias() -= alpha_hist[idx] * history[idx].y;
            }
            const LbfgsPair& latest = history.back();
            const double yy = latest.y.squaredNorm();
            const double sy_latest = latest.s.dot(latest.y);
            const double raw_gamma =
                (yy > std::numeric_limits<double>::min() && sy_latest > 0.0)
                    ? (sy_latest / yy)
                    : 1.0;
            const double gamma =
                (raw_gamma > 0.0 && std::isfinite(raw_gamma)) ? raw_gamma : 1.0;
            Eigen::VectorXd r_vec = gamma * q_vec;
            for (std::size_t idx = 0; idx < h_len; ++idx) {
                const double beta =
                    history[idx].rho * history[idx].y.dot(r_vec);
                r_vec.noalias() += history[idx].s * (alpha_hist[idx] - beta);
            }
            p = -r_vec;
        }

        double dg = cur.grad.dot(p);
        if (!(dg < 0.0) || !p.allFinite()) {
            history.clear();
            used_lbfgs = false;
            p = -cur.grad;
            dg = cur.grad.dot(p);
        }

        auto [accepted, next] = run_line_search(p, dg, used_lbfgs);
        if (!accepted && used_lbfgs) {
            history.clear();
            used_lbfgs = false;
            p = -cur.grad;
            dg = cur.grad.dot(p);
            auto retry = run_line_search(p, dg, false);
            accepted = retry.first;
            next = std::move(retry.second);
        }
        if (!accepted) {
            converged = (cur.grad.lpNorm<Eigen::Infinity>() <= grad_tol);
            break;
        }

        ++iterations;
        const double prev_nlml = cur.nlml;
        const Eigen::VectorXd s_vec = next.theta - theta;
        const Eigen::VectorXd y_vec = next.eval.grad - cur.grad;
        theta = std::move(next.theta);
        cur = std::move(next.eval);

        g_inf = cur.grad.lpNorm<Eigen::Infinity>();
        if (g_inf <= grad_tol) {
            converged = true;
            break;
        }

        const double rel_change =
            std::abs(prev_nlml - cur.nlml) / std::max(1.0, std::abs(prev_nlml));
        if (rel_change <= rel_nlml_tol) {
            if (cfg.relative_nlml_tol > 0.0 || !used_lbfgs) {
                converged = true;
                break;
            }
            // Reset L-BFGS curvature memory once before accepting machine-floor
            // stationarity so a stale Hessian cannot cause early exit.
            history.clear();
            continue;
        }

        const double sy = s_vec.dot(y_vec);
        const double s_norm = s_vec.norm();
        const double y_norm = y_vec.norm();
        if (sy > kMachEps * s_norm * y_norm && s_vec.allFinite() &&
            y_vec.allFinite()) {
            if (history.size() >= static_cast<std::size_t>(cfg.lbfgs_memory)) {
                history.pop_front();
            }
            history.push_back(LbfgsPair{s_vec, y_vec, 1.0 / sy});
        }
    }

    return HyperparameterOptimizationResult{
        cur.hp,     initial_nlml, cur.nlml, cur.grad.lpNorm<Eigen::Infinity>(),
        iterations, func_evals,   converged};
}

std::vector<SpectralMaternPullbackKernel::GeometryFoldResult>
SpectralMaternPullbackKernel::evaluateGeometryFolds(
    const PreparedPullbackJoint& prepared, const Eigen::VectorXd& targets,
    double energy_noise_var, double force_noise_var,
    const std::vector<std::vector<Eigen::Index>>& geometry_folds) const
{
    validatePrepared(prepared);
    requireNonNegativeFinite(energy_noise_var, "energy noise variance");
    requireNonNegativeFinite(force_noise_var, "force noise variance");
    const Eigen::Index n = prepared.n;
    const Eigen::Index channels = 1 + prepared.dim;
    const Eigen::Index m = n * channels;
    if (targets.size() != m || !targets.allFinite()) {
        throw std::invalid_argument("invalid geometry-fold targets");
    }

    std::vector<std::vector<Eigen::Index>> indices;
    indices.reserve(geometry_folds.size());
    for (const auto& fold: geometry_folds) {
        auto ordered = fold;
        std::sort(ordered.begin(), ordered.end());
        if (ordered.empty() || ordered.front() < 0 || ordered.back() >= n ||
            std::adjacent_find(ordered.begin(), ordered.end()) !=
                ordered.end()) {
            throw std::invalid_argument(
                "invalid or repeated index in geometry fold");
        }
        auto& b = indices.emplace_back();
        b.reserve(fold.size() * static_cast<std::size_t>(channels));
        for (const auto j: fold) {
            for (Eigen::Index c = 0; c < channels; ++c) {
                b.push_back(c * n + j);
            }
        }
    }
    if (indices.empty()) {
        return {};
    }

    Eigen::MatrixXd ky = jointEnergyForceCovariance(prepared, Derivative::None);
    ky.diagonal().head(n).array() += energy_noise_var;
    if (m > n) {
        ky.diagonal().tail(m - n).array() += force_noise_var;
    }
    Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt(ky);
    if (llt.info() != Eigen::Success || !ky.diagonal().allFinite()) {
        throw std::runtime_error("geometry-fold Cholesky failed");
    }
    const Eigen::VectorXd alpha = llt.solve(targets);
    if (!alpha.allFinite()) {
        throw std::runtime_error("nonfinite GP weights");
    }

    std::vector<GeometryFoldResult> results;
    results.reserve(indices.size());
    const double log_two_pi = std::log(2.0 * std::numbers::pi_v<double>);
    for (const auto& b: indices) {
        const auto width = static_cast<Eigen::Index>(b.size());
        const auto first = *std::min_element(b.begin(), b.end());
        const auto active = m - first;
        Eigen::MatrixXd panel = Eigen::MatrixXd::Zero(active, width);
        Eigen::VectorXd alpha_b(width);
        for (Eigen::Index j = 0; j < width; ++j) {
            const auto id = b[static_cast<std::size_t>(j)];
            panel(id - first, j) = 1.0;
            alpha_b(j) = alpha(id);
        }
        // Rows preceding first are provably zero. Do not form V^T V:
        // QR gives the precision square root without a rounded normal matrix.
        ky.bottomRightCorner(active, active)
            .triangularView<Eigen::Lower>()
            .solveInPlace(panel);
        Eigen::HouseholderQR<Eigen::Ref<Eigen::MatrixXd>> qr(panel);
        const Eigen::MatrixXd r =
            qr.matrixQR().topRows(width).triangularView<Eigen::Upper>();
        if (!r.allFinite() || (r.diagonal().array() == 0.0).any()) {
            throw std::runtime_error("geometry-fold precision is singular");
        }
        const auto upper = r.triangularView<Eigen::Upper>();
        const auto transposed = r.transpose().triangularView<Eigen::Lower>();
        const Eigen::VectorXd z = transposed.solve(alpha_b);
        auto& f = results.emplace_back();
        f.residual = upper.solve(z);
        const Eigen::MatrixXd inverse_r =
            upper.solve(Eigen::MatrixXd::Identity(width, width));
        f.observation_variance = inverse_r.rowwise().squaredNorm();
        f.mahalanobis_squared = z.squaredNorm();
        f.log_predictive_density =
            r.diagonal().array().abs().log().sum() -
            0.5 * (f.mahalanobis_squared +
                   static_cast<double>(width) * log_two_pi);
        if (!f.residual.allFinite() || !f.observation_variance.allFinite() ||
            (f.observation_variance.array() <= 0.0).any() ||
            !std::isfinite(f.log_predictive_density)) {
            throw std::runtime_error("nonfinite geometry-fold prediction");
        }
    }
    return results;
}

SpectralMaternPullbackKernel::LooEvaluationResult
SpectralMaternPullbackKernel::evaluateLooPredictions(
    const PreparedPullbackJoint& prepared, const Eigen::VectorXd& targets,
    double energy_noise_var, double force_noise_var) const
{
    validatePrepared(prepared);
    requireNonNegativeFinite(energy_noise_var, "energy noise variance");
    requireNonNegativeFinite(force_noise_var, "force noise variance");

    const Eigen::Index n = prepared.n;
    const Eigen::Index dim = prepared.dim;
    const Eigen::Index m = (1 + dim) * n;
    if (targets.size() != m || !targets.allFinite()) {
        throw std::invalid_argument(
            "evaluateLooPredictions targets have invalid size or non-finite "
            "entries");
    }
    if (m == 0) {
        return LooEvaluationResult{Eigen::VectorXd(0),
                                   Eigen::VectorXd(0),
                                   0.0,
                                   0.0,
                                   0.0,
                                   0.0,
                                   0.0,
                                   0.0,
                                   true};
    }

    Eigen::MatrixXd k_y =
        jointEnergyForceCovariance(prepared, Derivative::None);
    k_y.diagonal().head(n).array() += energy_noise_var;
    if (m > n) {
        k_y.diagonal().tail(m - n).array() += force_noise_var;
    }

    const Eigen::LLT<Eigen::MatrixXd> llt(k_y);
    if (llt.info() != Eigen::Success) {
        return LooEvaluationResult{};
    }

    const auto& l_mat = llt.matrixLLT();
    const auto diag = l_mat.diagonal();
    if (!(diag.array() > 0.0).all() || !diag.allFinite()) {
        return LooEvaluationResult{};
    }

    const double log_det = 2.0 * diag.array().log().sum();
    const auto lower = l_mat.triangularView<Eigen::Lower>();

    Eigen::VectorXd alpha = targets;
    lower.solveInPlace(alpha);
    const double data_fit = alpha.squaredNorm();
    l_mat.transpose().triangularView<Eigen::Upper>().solveInPlace(alpha);

    const double log_two_pi = std::log(2.0 * std::numbers::pi_v<double>);
    const double nlml =
        0.5 * (data_fit + log_det + static_cast<double>(m) * log_two_pi);
    if (!std::isfinite(nlml) || !alpha.allFinite()) {
        return LooEvaluationResult{};
    }

    // Exact diagonal of K_y^{-1} = L^{-T} L^{-1}:
    // [K_y^{-1}]_{ii} = ||L^{-1} e_i||_2^2 (strictly positive).
    Eigen::MatrixXd inv_l = Eigen::MatrixXd::Identity(m, m);
    lower.solveInPlace(inv_l);
    const Eigen::VectorXd k_inv_diag =
        inv_l.colwise().squaredNorm().transpose();
    if (!(k_inv_diag.array() > 0.0).all() || !k_inv_diag.allFinite()) {
        return LooEvaluationResult{};
    }

    // Rasmussen & Williams Eq. (5.12):
    //   sigma^2_{LOO,i} = 1 / [K_y^{-1}]_{ii},
    //   y_i - mu_{LOO,i} = alpha_i / [K_y^{-1}]_{ii} = alpha_i *
    //   sigma^2_{LOO,i}, mu_{LOO,i} = y_i - (y_i - mu_{LOO,i}).
    LooEvaluationResult out;
    out.loo_variance = k_inv_diag.cwiseInverse();
    const Eigen::VectorXd resid = alpha.cwiseProduct(out.loo_variance);
    out.loo_mean = targets - resid;

    const auto energy_resid = resid.head(n);
    out.energy_mae = energy_resid.cwiseAbs().mean();
    out.energy_rmse =
        std::sqrt(energy_resid.squaredNorm() / static_cast<double>(n));

    if (m > n) {
        const auto force_resid = resid.tail(m - n);
        out.force_mae = force_resid.cwiseAbs().mean();
        out.force_rmse =
            std::sqrt(force_resid.squaredNorm() / static_cast<double>(m - n));
    } else {
        out.force_mae = 0.0;
        out.force_rmse = 0.0;
    }

    out.loo_log_predictive_density =
        -0.5 * (out.loo_variance.array().log().sum() +
                static_cast<double>(m) * log_two_pi +
                (alpha.array().square() * out.loo_variance.array()).sum());
    out.nlml = nlml;

    if (!out.loo_mean.allFinite() || !out.loo_variance.allFinite() ||
        !(out.loo_variance.array() > 0.0).all() ||
        !std::isfinite(out.energy_mae) || !std::isfinite(out.energy_rmse) ||
        !std::isfinite(out.force_mae) || !std::isfinite(out.force_rmse) ||
        !std::isfinite(out.loo_log_predictive_density)) {
        return LooEvaluationResult{};
    }

    out.valid = true;
    return out;
}

Eigen::MatrixXd SpectralMaternPullbackKernel::spectralFeatureMatrix(
    const Eigen::MatrixXd& positions, Eigen::Index n_features,
    std::uint64_t seed) const
{
    if (n_features <= 0) {
        throw std::invalid_argument(
            "spectralFeatureMatrix requires n_features > 0");
    }
    const auto points = evaluatePoints(positions);
    const Eigen::Index n_pts = positions.rows();
    const Eigen::Index dims = chart_->anchor().size();
    const Eigen::Index rank = chart_->rank();
    const Eigen::Index n_rows = (1 + dims) * n_pts;
    const bool has_residual = (residual_variance_ > 0.0);
    const Eigen::Index total_cols =
        has_residual ? (2 * n_features) : n_features;

    Eigen::MatrixXd psi = Eigen::MatrixXd::Zero(n_rows, total_cols);

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> phase_dist(
        0.0, 2.0 * std::numbers::pi_v<double>);

    // 1. Pullback Student-t Bochner RFF block:
    //    omega_m = (sqrt(nu) / (l * sqrt(u_m))) * z_m,  u_m ~ Gamma(nu, 1)
    const double nu =
        (smoothness_ == Smoothness::Matern52) ? kMatern52Nu : kMatern72Nu;
    std::gamma_distribution<double> gamma_pull(nu, 1.0);
    const double amp_pull =
        std::sqrt(2.0 * magnitude_variance_ / static_cast<double>(n_features));
    const double sqrt_nu_over_l = std::sqrt(nu) / length_scale_;

    Eigen::VectorXd omega(rank);
    for (Eigen::Index m = 0; m < n_features; ++m) {
        const double u = std::max(kMachEps, gamma_pull(rng));
        const double scale = sqrt_nu_over_l / std::sqrt(u);
        for (Eigen::Index r = 0; r < rank; ++r) {
            omega(r) = scale * normal(rng);
        }
        const double phase = phase_dist(rng);
        for (Eigen::Index i = 0; i < n_pts; ++i) {
            const auto& pt = points[static_cast<std::size_t>(i)];
            const double arg = omega.dot(pt.coordinates) + phase;
            psi(i, m) = amp_pull * std::cos(arg);
            const double grad_coeff = -amp_pull * std::sin(arg);
            const Eigen::VectorXd jt_omega = pt.jacobian.transpose() * omega;
            for (Eigen::Index d = 0; d < dims; ++d) {
                psi((1 + d) * n_pts + i, m) = grad_coeff * jt_omega(d);
            }
        }
    }

    // 2. Nullspace-completing isotropic Cartesian Matern-5/2 RFF block
    if (has_residual) {
        std::gamma_distribution<double> gamma_iso(kMatern52Nu, 1.0);
        const double amp_iso = std::sqrt(2.0 * residual_variance_ /
                                         static_cast<double>(n_features));
        const double sqrt_52_over_lp =
            std::sqrt(kMatern52Nu) / residual_length_scale_;
        Eigen::VectorXd omega_iso(dims);
        for (Eigen::Index m = 0; m < n_features; ++m) {
            const double u = std::max(kMachEps, gamma_iso(rng));
            const double scale = sqrt_52_over_lp / std::sqrt(u);
            for (Eigen::Index d = 0; d < dims; ++d) {
                omega_iso(d) = scale * normal(rng);
            }
            const double phase = phase_dist(rng);
            const Eigen::Index col = n_features + m;
            for (Eigen::Index i = 0; i < n_pts; ++i) {
                const auto& pt = points[static_cast<std::size_t>(i)];
                const double arg = omega_iso.dot(pt.cartesian) + phase;
                psi(i, col) = amp_iso * std::cos(arg);
                const double grad_coeff = -amp_iso * std::sin(arg);
                for (Eigen::Index d = 0; d < dims; ++d) {
                    psi((1 + d) * n_pts + i, col) = grad_coeff * omega_iso(d);
                }
            }
        }
    }

    return psi;
}

}  // namespace gpr
