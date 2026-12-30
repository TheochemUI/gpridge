// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "HessianSurrogate.h"

#include <rgsafemath_exp.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

#include "gpr/linalg/Backend.h"
#include "gpr/ml/RgminOpt.h"

namespace gpr {
namespace {

// A value and its derivative along one hyperparameter. The covariance
// formula is written once and evaluated with double or with Dual.
struct Dual {
    double v = 0.0;
    double d = 0.0;
};
inline Dual operator+(Dual a, Dual b)
{
    return {a.v + b.v, a.d + b.d};
}
inline Dual operator-(Dual a, Dual b)
{
    return {a.v - b.v, a.d - b.d};
}
inline Dual operator*(Dual a, Dual b)
{
    return {a.v * b.v, a.d * b.v + a.v * b.d};
}

// The inner products under the metric diag(1/l^2) that fix one block of the
// covariance. Left rows belong to observation i, right rows to j, and
// delta = f_i - f_j.
struct BlockProducts {
    EigenMatrix cross;            // <left row, right row>
    Eigen::VectorXd left_delta;   // <left row, delta>
    Eigen::VectorXd right_delta;  // <right row, delta>
    EigenMatrix left_metric;      // <direction, direction> within i
    EigenMatrix right_metric;     // the same within j
    double distance = 0.0;        // <delta, delta>
};

// One product, as a value or with its derivative from a second set.
template <typename Real>
struct Reader;
template <>
struct Reader<double> {
    const BlockProducts& value;
    template <typename Get>
    double operator()(Get get) const
    {
        return get(value);
    }
    [[nodiscard]] double kernel() const
    {
        return rgsafemath_exp_scalar(-0.5 * value.distance);
    }
};
template <>
struct Reader<Dual> {
    const BlockProducts& value;
    const BlockProducts& slope;
    template <typename Get>
    Dual operator()(Get get) const
    {
        return {get(value), get(slope)};
    }
    [[nodiscard]] Dual kernel() const
    {
        const double k = rgsafemath_exp_scalar(-0.5 * value.distance);
        return {k, -0.5 * k * slope.distance};
    }
};

// Row layout of one observation: energy, directions, direction pairs a <= b.
struct RowShape {
    int directions = 0;
    bool has_hessian = false;

    [[nodiscard]] int count() const
    {
        return 1 + directions +
               (has_hessian ? directions * (directions + 1) / 2 : 0);
    }
    // For each Hessian row, its two directions.
    [[nodiscard]] std::vector<std::pair<int, int>> pairs() const
    {
        std::vector<std::pair<int, int>> out;
        if (!has_hessian) return out;
        for (int a = 0; a < directions; ++a) {
            for (int b = a; b < directions; ++b)
                out.emplace_back(a, b);
        }
        return out;
    }
};

// Covariances of all rows of one observation with all rows of another, for
// unit signal variance. With d the scaled separation, a right row applied
// to the kernel is k p, p = a + b.d + (u.d)(v.d) - u.v; m = grad p. A left
// direction t gives k (t.m - p t.d), a left Hessian row over (t, w) gives
// k ((t.u)(w.v) + (t.v)(w.u) - t.d w.m - t.m w.d + p (t.d w.d - t.w)) plus
// the first-derivative form along d^2 f / dt dw.
template <typename Real, typename Emit>
void covarianceBlock(const RowShape& left, const RowShape& right,
                     const Reader<Real>& read, Emit&& emit)
{
    const auto left_pairs = left.pairs();
    const auto right_pairs = right.pairs();
    const int left_linear = left.count() - 1;
    const Real k = read.kernel();
    std::vector<Real> slope(static_cast<std::size_t>(left_linear));
    std::vector<Real> along(static_cast<std::size_t>(left_linear));
    for (int r = 0; r < left_linear; ++r) {
        along[r] =
            read([r](const BlockProducts& q) { return q.left_delta[r]; });
    }
    for (int s = 0; s < right.count(); ++s) {
        const bool energy = s == 0;
        const bool curved = s > right.directions;
        const int column = s - 1;
        int u = 0;
        int v = 0;
        Real ud{};
        Real vd{};
        Real p{};
        if (energy) {
            p = read([](const BlockProducts&) { return 1.0; });
            if constexpr (std::is_same_v<Real, Dual>) p.d = 0.0;
        } else {
            p = read([column](const BlockProducts& q) {
                return q.right_delta[column];
            });
        }
        if (curved) {
            std::tie(u, v) =
                right_pairs[static_cast<std::size_t>(s - 1 - right.directions)];
            ud = read([u](const BlockProducts& q) { return q.right_delta[u]; });
            vd = read([v](const BlockProducts& q) { return q.right_delta[v]; });
            p = p + ud * vd - read([u, v](const BlockProducts& q) {
                    return q.right_metric(u, v);
                });
        }
        for (int r = 0; r < left_linear; ++r) {
            Real m{};
            if (!energy) {
                m = read([r, column](const BlockProducts& q) {
                    return q.cross(r, column);
                });
            }
            if (curved) {
                m = m + read([r, u](const BlockProducts& q) {
                            return q.cross(r, u);
                        }) * vd +
                    read([r, v](const BlockProducts& q) {
                        return q.cross(r, v);
                    }) * ud;
            }
            slope[r] = m;
        }
        emit(0, s, k * p);
        for (int r = 0; r < left_linear; ++r) {
            Real value = slope[r] - p * along[r];
            if (r >= left.directions) {
                const auto [t, w] =
                    left_pairs[static_cast<std::size_t>(r - left.directions)];
                value = value - along[t] * slope[w] - slope[t] * along[w] +
                        p * (along[t] * along[w] -
                             read([t = t, w = w](const BlockProducts& q) {
                                 return q.left_metric(t, w);
                             }));
                if (curved) {
                    const auto at = [&](int row, int col) {
                        return read([row, col](const BlockProducts& q) {
                            return q.cross(row, col);
                        });
                    };
                    value = value + at(t, u) * at(w, v) + at(t, v) * at(w, u);
                }
            }
            emit(r + 1, s, k * value);
        }
    }
}

// Orthonormal basis of the displacements that are neither a translation nor
// a rotation. Its size is 3 n - 6, or 3 n - 5 for collinear atoms.
Eigen::MatrixXd internalDirections(const Eigen::VectorXd& positions)
{
    const Eigen::Index n = positions.size() / 3;
    const Eigen::Map<const Eigen::Matrix3Xd> x(positions.data(), 3, n);
    const Eigen::Vector3d centre = x.rowwise().mean();
    const double extent = (x.colwise() - centre).norm();
    Eigen::MatrixXd rigid = Eigen::MatrixXd::Zero(3 * n, 6);
    for (Eigen::Index atom = 0; atom < n; ++atom) {
        const Eigen::Vector3d r = (x.col(atom) - centre) / extent;
        for (int axis = 0; axis < 3; ++axis) {
            const Eigen::Vector3d e = Eigen::Vector3d::Unit(axis);
            rigid.block<3, 1>(3 * atom, axis) =
                e / std::sqrt(static_cast<double>(n));
            rigid.block<3, 1>(3 * atom, 3 + axis) = e.cross(r);
        }
    }
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(rigid, Eigen::ComputeFullU);
    Eigen::Index rank = 0;
    for (Eigen::Index i = 0; i < 6; ++i) {
        if (svd.singularValues()[i] > 1e-7) ++rank;
    }
    return svd.matrixU().rightCols(3 * n - rank);
}

// Second derivative of 1/|bond| along the displacements w and z of its bond
// vector.
double inverseDistanceCurvature(const Eigen::Vector3d& bond, double inverse,
                                const Eigen::Vector3d& w,
                                const Eigen::Vector3d& z)
{
    const double cube = inverse * inverse * inverse;
    return cube *
           (3.0 * inverse * inverse * bond.dot(w) * bond.dot(z) - w.dot(z));
}

// Rows whose prior variance vanishes, such as the gradient out of the plane
// of a planar molecule, carry no information. The factor sees a unit
// diagonal and a zero row there.
constexpr double kEmptyRow = 1e-24;

// Fraction of each row's prior variance added to the diagonal. Long length
// scales make the prior singular to rounding. A shift that only appeared when
// the factorization fails would put steps into the likelihood, and the search
// would stop on one far from the maximum. It grows only when this is too small.
constexpr double kShift = 1e-12;
constexpr double kLastShift = 1e-8;

class LikelihoodObjective {
public:
    explicit LikelihoodObjective(const HessianSurrogate& model) : model_(model)
    {
    }

    double evaluateEnergy(const Eigen::VectorXd& parameters, const EigenMatrix&,
                          const Eigen::VectorXd&, const Eigen::VectorXd&)
    {
        return model_.negativeLogLikelihood(parameters, nullptr);
    }

    void evaluate(const Eigen::VectorXd& parameters, const EigenMatrix&,
                  const Eigen::VectorXd&, const Eigen::VectorXd&,
                  EnergyAndGradient& result)
    {
        result.energy =
            model_.negativeLogLikelihood(parameters, &result.gradient);
    }

private:
    const HessianSurrogate& model_;
};

}  // namespace

HessianSurrogate::HessianSurrogate(const std::vector<int>& atom_types)
    : n_atoms_(static_cast<int>(atom_types.size()))
{
    if (n_atoms_ < 2) {
        throw std::invalid_argument("a surrogate needs at least two atoms");
    }
    std::map<std::pair<int, int>, int> groups;
    for (int a = 0; a < n_atoms_; ++a) {
        for (int b = a + 1; b < n_atoms_; ++b) {
            groups.emplace(std::minmax(atom_types[a], atom_types[b]), 0);
        }
    }
    for (auto& entry: groups)
        entry.second = n_groups_++;
    for (int a = 0; a < n_atoms_; ++a) {
        for (int b = a + 1; b < n_atoms_; ++b) {
            first_.push_back(a);
            second_.push_back(b);
            group_.push_back(
                groups.at(std::minmax(atom_types[a], atom_types[b])));
        }
    }
    length_scales_ = Eigen::VectorXd::Zero(n_groups_);
}

HessianSurrogate::Geometry HessianSurrogate::geometry(
    const Eigen::VectorXd& positions) const
{
    if (positions.size() != 3 * n_atoms_ || !positions.allFinite()) {
        throw std::invalid_argument(
            "positions must be 3 finite coordinates per atom");
    }
    Geometry out;
    const auto pairs = static_cast<Eigen::Index>(group_.size());
    out.features.resize(pairs);
    out.bonds.resize(3, pairs);
    for (Eigen::Index p = 0; p < pairs; ++p) {
        out.bonds.col(p) = positions.segment<3>(3 * first_[p]) -
                           positions.segment<3>(3 * second_[p]);
        out.features[p] = 1.0 / out.bonds.col(p).norm();
        if (!std::isfinite(out.features[p])) {
            throw std::invalid_argument("two atoms coincide");
        }
    }
    return out;
}

void HessianSurrogate::observe(const Eigen::VectorXd& positions, double energy,
                               const Eigen::VectorXd& gradient,
                               const Eigen::MatrixXd* hessian,
                               const HessianSurrogateNoise& noise)
{
    const Geometry here = geometry(positions);
    const Eigen::Index dof = positions.size();
    if (gradient.size() != dof || !gradient.allFinite() ||
        !std::isfinite(energy)) {
        throw std::invalid_argument("energy and gradient must be finite");
    }
    if (hessian != nullptr &&
        (hessian->rows() != dof || hessian->cols() != dof ||
         !hessian->allFinite())) {
        throw std::invalid_argument("Hessian must be square and finite");
    }
    for (const double value: {noise.energy, noise.gradient, noise.hessian}) {
        if (!(value >= 0.0) || !std::isfinite(value)) {
            throw std::invalid_argument("noise must be non-negative");
        }
    }

    const Eigen::MatrixXd directions = internalDirections(positions);
    Observation row;
    row.features = here.features;
    row.directions = static_cast<int>(directions.cols());
    row.has_hessian = hessian != nullptr;
    const RowShape shape{row.directions, row.has_hessian};
    const auto curvature_pairs = shape.pairs();
    const int d = row.directions;
    row.rows.resize(here.features.size(), shape.count() - 1);
    Eigen::Matrix3Xd relative(3, d);
    for (Eigen::Index p = 0; p < here.features.size(); ++p) {
        relative = directions.middleRows<3>(3 * first_[p]) -
                   directions.middleRows<3>(3 * second_[p]);
        const Eigen::Vector3d bond = here.bonds.col(p);
        const double inverse = here.features[p];
        row.rows.row(p).head(d) =
            -inverse * inverse * inverse * bond.transpose() * relative;
        for (std::size_t c = 0; c < curvature_pairs.size(); ++c) {
            const auto [a, b] = curvature_pairs[c];
            row.rows(p, d + static_cast<Eigen::Index>(c)) =
                inverseDistanceCurvature(bond, inverse, relative.col(a),
                                         relative.col(b));
        }
    }
    row.targets.resize(shape.count());
    row.noise_variances.resize(shape.count());
    row.targets[0] = energy;
    row.targets.segment(1, d) = directions.transpose() * gradient;
    row.noise_variances[0] = noise.energy * noise.energy;
    row.noise_variances.segment(1, d).setConstant(noise.gradient *
                                                  noise.gradient);
    if (hessian != nullptr) {
        const Eigen::MatrixXd projected =
            directions.transpose() * (*hessian) * directions;
        for (std::size_t c = 0; c < curvature_pairs.size(); ++c) {
            const auto [a, b] = curvature_pairs[c];
            const auto at = 1 + d + static_cast<Eigen::Index>(c);
            row.targets[at] = 0.5 * (projected(a, b) + projected(b, a));
            // Off the diagonal the mean of two independent elements counts.
            row.noise_variances[at] =
                (a == b ? 1.0 : 0.5) * noise.hessian * noise.hessian;
        }
    }

    if (observations_.empty()) {
        Eigen::VectorXd total = Eigen::VectorXd::Zero(n_groups_);
        Eigen::VectorXd members = Eigen::VectorXd::Zero(n_groups_);
        for (Eigen::Index p = 0; p < here.features.size(); ++p) {
            total[group_[p]] += here.features[p];
            members[group_[p]] += 1.0;
        }
        length_scales_ = total.cwiseQuotient(members);
    }
    noisy_ = noisy_ || (row.noise_variances.array() > 0.0).any();
    row_count_ += row.count();
    observations_.push_back(std::move(row));
}

Eigen::VectorXd HessianSurrogate::metric(const Eigen::VectorXd& lengths) const
{
    Eigen::VectorXd out(static_cast<Eigen::Index>(group_.size()));
    for (Eigen::Index p = 0; p < out.size(); ++p) {
        const double length = lengths[group_[p]];
        out[p] = 1.0 / (length * length);
    }
    return out;
}

// The highest observed energy, so that the surface far from the data is a
// barrier and not a well.
double HessianSurrogate::meanEnergy() const
{
    double highest = -std::numeric_limits<double>::infinity();
    for (const Observation& o: observations_) {
        highest = std::max(highest, o.targets[0]);
    }
    return highest;
}

namespace {

template <typename Observation>
BlockProducts blockProducts(const Observation& left, const Observation& right,
                            const Eigen::VectorXd& metric)
{
    BlockProducts out;
    const Eigen::VectorXd weighted =
        metric.cwiseProduct(left.features - right.features);
    const Eigen::MatrixXd right_rows = metric.asDiagonal() * right.rows;
    const auto left_directions = left.rows.leftCols(left.directions);
    const auto right_directions = right.rows.leftCols(right.directions);
    out.cross.noalias() = left.rows.transpose() * right_rows;
    out.left_delta.noalias() = left.rows.transpose() * weighted;
    out.right_delta.noalias() = right.rows.transpose() * weighted;
    out.left_metric.noalias() =
        left_directions.transpose() * metric.asDiagonal() * left_directions;
    out.right_metric.noalias() =
        right_directions.transpose() * right_rows.leftCols(right.directions);
    out.distance = weighted.dot(left.features - right.features);
    return out;
}

template <typename Observation>
RowShape shapeOf(const Observation& o)
{
    return {o.directions, o.has_hessian};
}

}  // namespace

bool HessianSurrogate::factorize(const Eigen::VectorXd& lengths,
                                 double signal_variance, Factor& out) const
{
    const Eigen::VectorXd weights = metric(lengths);
    if (!weights.allFinite()) return false;
    EigenMatrix prior(row_count_, row_count_);
    Eigen::VectorXd targets(row_count_);
    Eigen::VectorXd noise(row_count_);
    const double mean = meanEnergy();
    Eigen::Index row = 0;
    for (std::size_t i = 0; i < observations_.size(); ++i) {
        const Observation& left = observations_[i];
        Eigen::Index column = 0;
        for (std::size_t j = 0; j <= i; ++j) {
            const Observation& right = observations_[j];
            const BlockProducts products = blockProducts(left, right, weights);
            covarianceBlock<double>(shapeOf(left), shapeOf(right),
                                    Reader<double>{products},
                                    [&](int r, int s, double value) {
                                        prior(row + r, column + s) = value;
                                        prior(column + s, row + r) = value;
                                    });
            column += right.count();
        }
        targets.segment(row, left.count()) = left.targets;
        targets[row] -= mean;
        noise.segment(row, left.count()) = left.noise_variances;
        row += left.count();
    }
    if (!prior.allFinite()) return false;

    out.scale.resize(row_count_);
    const double largest = prior.diagonal().maxCoeff();
    for (Eigen::Index i = 0; i < row_count_; ++i) {
        const double variance = prior(i, i);
        out.scale[i] =
            variance > kEmptyRow * largest ? 1.0 / std::sqrt(variance) : 0.0;
    }
    EigenMatrix scaled =
        out.scale.asDiagonal() * prior * out.scale.asDiagonal();
    for (Eigen::Index i = 0; i < row_count_; ++i) {
        scaled(i, i) = 1.0 + kShift;
        if (signal_variance > 0.0) {
            scaled(i, i) +=
                out.scale[i] * out.scale[i] * noise[i] / signal_variance;
        }
    }
    out.shift = kShift;
    while (!gpr::linalg::cholesky(scaled, out.lower)) {
        const double next = 10.0 * out.shift;
        if (next > 1.5 * kLastShift) return false;
        scaled.diagonal().array() += next - out.shift;
        out.shift = next;
    }
    const Eigen::VectorXd scaled_targets = out.scale.cwiseProduct(targets);
    const Eigen::VectorXd solved = gpr::linalg::back_solve(
        out.lower, gpr::linalg::forward_solve(out.lower, scaled_targets));
    const double quadratic = scaled_targets.dot(solved);
    out.weights = out.scale.cwiseProduct(solved);
    const auto informative =
        static_cast<double>((out.scale.array() > 0.0).count());
    if (signal_variance > 0.0) {
        out.signal_variance = signal_variance;
    } else {
        out.signal_variance = quadratic / informative;
        // A constant surface has no signal to scale.
        if (!(out.signal_variance > 0.0)) out.signal_variance = 1.0;
    }
    double log_scale = 0.0;
    for (Eigen::Index i = 0; i < row_count_; ++i) {
        if (out.scale[i] > 0.0) log_scale += std::log(out.scale[i]);
    }
    const double two_pi = 2.0 * std::acos(-1.0);
    out.negative_log_likelihood =
        0.5 * quadratic / out.signal_variance +
        gpr::linalg::log_det_cholesky(out.lower) - log_scale +
        0.5 * informative * std::log(two_pi * out.signal_variance);
    return std::isfinite(out.negative_log_likelihood);
}

double HessianSurrogate::negativeLogLikelihood(
    const Eigen::VectorXd& log_parameters, Eigen::VectorXd* gradient) const
{
    const Eigen::Index count = n_groups_ + (noisy_ ? 1 : 0);
    if (log_parameters.size() != count) {
        throw std::invalid_argument("wrong number of hyperparameters");
    }
    if (gradient != nullptr) gradient->setZero(count);
    const Eigen::VectorXd lengths =
        log_parameters.head(n_groups_).array().exp();
    const double signal = noisy_ ? std::exp(log_parameters[n_groups_]) : 0.0;
    Factor factor;
    if (!log_parameters.allFinite() || !factorize(lengths, signal, factor)) {
        return std::numeric_limits<double>::infinity();
    }
    if (gradient == nullptr) return factor.negative_log_likelihood;

    // Each derivative is 1/2 sum_ij weight_ij dK_ij with
    // weight = K^-1 - a a^T / s^2.
    EigenMatrix weight = gpr::linalg::cholesky_inverse(factor.lower);
    weight =
        (factor.scale.asDiagonal() * weight * factor.scale.asDiagonal()).eval();
    weight.noalias() -=
        factor.weights * factor.weights.transpose() / factor.signal_variance;
    const Eigen::VectorXd full_metric = metric(lengths);
    for (int g = 0; g < n_groups_; ++g) {
        // d(1/l^2) / d log l = -2 / l^2 on the pairs of this group.
        Eigen::VectorXd slope_metric =
            Eigen::VectorXd::Zero(full_metric.size());
        for (Eigen::Index p = 0; p < slope_metric.size(); ++p) {
            if (group_[p] == g) slope_metric[p] = -2.0 * full_metric[p];
        }
        double total = 0.0;
        Eigen::Index row = 0;
        for (std::size_t i = 0; i < observations_.size(); ++i) {
            Eigen::Index column = 0;
            for (std::size_t j = 0; j <= i; ++j) {
                const BlockProducts value = blockProducts(
                    observations_[i], observations_[j], full_metric);
                const BlockProducts slope = blockProducts(
                    observations_[i], observations_[j], slope_metric);
                double block = 0.0;
                covarianceBlock<Dual>(
                    shapeOf(observations_[i]), shapeOf(observations_[j]),
                    Reader<Dual>{value, slope}, [&](int r, int s, Dual entry) {
                        const double shifted =
                            i == j && r == s ? 1.0 + factor.shift : 1.0;
                        block +=
                            shifted * weight(row + r, column + s) * entry.d;
                    });
                total += (i == j ? 0.5 : 1.0) * block;
                column += observations_[j].count();
            }
            row += observations_[i].count();
        }
        (*gradient)[g] = total;
    }
    if (noisy_) {
        double trace = 0.0;
        double quadratic = 0.0;
        double informative = 0.0;
        Eigen::Index row = 0;
        const double mean = meanEnergy();
        for (const Observation& o: observations_) {
            for (Eigen::Index r = 0; r < o.count(); ++r, ++row) {
                trace += weight(row, row) * o.noise_variances[r] / signal;
                quadratic += factor.weights[row] *
                             (o.targets[r] - (r == 0 ? mean : 0.0));
                if (factor.scale[row] > 0.0) informative += 1.0;
            }
        }
        (*gradient)[n_groups_] =
            0.5 * (informative - trace - quadratic / signal);
    }
    return factor.negative_log_likelihood;
}

bool HessianSurrogate::fit(bool optimize)
{
    if (observations_.empty()) {
        throw std::logic_error("the surrogate has no observations");
    }
    Eigen::VectorXd lengths = length_scales_;
    double signal = 0.0;
    if (noisy_) {
        signal = signal_variance_;
        if (!fitted_) {
            Factor start;
            if (factorize(lengths, 0.0, start)) signal = start.signal_variance;
        }
    }
    if (optimize) {
        const Eigen::Index count = n_groups_ + (noisy_ ? 1 : 0);
        Eigen::VectorXd start(count);
        start.head(n_groups_) = lengths.array().log();
        if (noisy_) start[n_groups_] = std::log(signal);
        ScgOptimizationSettings settings;
        settings.common.max_iter = 60;
        settings.common.tolerance_func = 1e-6;
        settings.common.tolerance_sol = 1e-6;
        settings.common.report_level = 0;
        funcmin::MapObjectiveConfig config;
        config.prior_weight = Eigen::VectorXd::Zero(count);
        // A factor of e^4 either way of the descriptor's own size.
        config.parameter_lower = start.array() - 4.0;
        config.parameter_upper = start.array() + 4.0;
        if (noisy_) {
            config.parameter_lower[n_groups_] = start[n_groups_] - 12.0;
            config.parameter_upper[n_groups_] = start[n_groups_] + 12.0;
        }
        LikelihoodObjective objective(*this);
        funcmin::RgminOpt optimizer;
        optimizer.setMethod(RGMIN_LBFGS);
        optimizer.setInitialLogMove(0.5);
        optimizer.setAlgorithmSettings(settings);
        Eigen::VectorXd trial = start;
        optimizer.optimize(EigenMatrix{}, Eigen::VectorXd{}, Eigen::VectorXd{},
                           trial, &LikelihoodObjective::evaluate, objective,
                           0.0, Eigen::VectorXd{}, &config);
        // Near the interpolation limit rounding in the likelihood stops the
        // line search before the tolerance. The last accepted point still
        // counts when it improves on the start.
        if (trial.allFinite() && negativeLogLikelihood(trial, nullptr) <
                                     negativeLogLikelihood(start, nullptr)) {
            lengths = trial.head(n_groups_).array().exp();
            if (noisy_) signal = std::exp(trial[n_groups_]);
        }
    }
    Factor factor;
    if (!factorize(lengths, signal, factor)) return false;

    const auto pairs = static_cast<Eigen::Index>(group_.size());
    const auto count = static_cast<Eigen::Index>(observations_.size());
    const Eigen::VectorXd inverse_length = metric(lengths).cwiseSqrt();
    mean_values_.resize(count);
    mean_slopes_.setZero(pairs, count);
    mean_curvatures_.assign(observations_.size(), Eigen::MatrixXd());
    Eigen::Index row = 0;
    for (Eigen::Index j = 0; j < count; ++j) {
        const Observation& o = observations_[static_cast<std::size_t>(j)];
        const Eigen::VectorXd weights = factor.weights.segment(row, o.count());
        mean_values_[j] = weights[0];
        mean_slopes_.col(j) =
            inverse_length.cwiseProduct(o.rows * weights.tail(o.count() - 1));
        if (o.has_hessian) {
            Eigen::MatrixXd core =
                Eigen::MatrixXd::Zero(o.directions, o.directions);
            Eigen::Index at = 1 + o.directions;
            for (const auto& [a, b]: shapeOf(o).pairs()) {
                core(a, b) += 0.5 * weights[at];
                core(b, a) += 0.5 * weights[at];
                ++at;
            }
            const Eigen::MatrixXd scaled =
                inverse_length.asDiagonal() * o.rows.leftCols(o.directions);
            mean_curvatures_[static_cast<std::size_t>(j)] =
                scaled * core * scaled.transpose();
        }
        row += o.count();
    }
    length_scales_ = lengths;
    signal_variance_ = factor.signal_variance;
    log_likelihood_ = -factor.negative_log_likelihood;
    mean_ = meanEnergy();
    fitted_observations_ = observations_.size();
    factor_ = std::move(factor);
    fitted_ = true;
    return true;
}

HessianSurrogatePrediction HessianSurrogate::predict(
    const Eigen::VectorXd& positions, bool with_gradient, bool with_hessian,
    bool with_deviation) const
{
    if (!fitted_) throw std::logic_error("the surrogate is not fitted");
    const Geometry here = geometry(positions);
    const Eigen::VectorXd squared = metric(length_scales_);
    const Eigen::VectorXd inverse_length = squared.cwiseSqrt();
    const Eigen::Index pairs = here.features.size();
    HessianSurrogatePrediction out;
    out.energy = mean_;
    Eigen::VectorXd slope = Eigen::VectorXd::Zero(pairs);
    Eigen::MatrixXd curvature;
    if (with_hessian) curvature.setZero(pairs, pairs);
    double identity = 0.0;
    for (std::size_t j = 0; j < fitted_observations_; ++j) {
        const auto column = static_cast<Eigen::Index>(j);
        const Eigen::VectorXd delta = inverse_length.cwiseProduct(
            here.features - observations_[j].features);
        const double k = rgsafemath_exp_scalar(-0.5 * delta.squaredNorm());
        double p = mean_values_[column] + mean_slopes_.col(column).dot(delta);
        Eigen::VectorXd m = mean_slopes_.col(column);
        const Eigen::MatrixXd& c = mean_curvatures_[j];
        if (c.size() != 0) {
            const Eigen::VectorXd bent = c * delta;
            p += delta.dot(bent) - c.trace();
            m += 2.0 * bent;
        }
        out.energy += k * p;
        if (!with_gradient && !with_hessian) continue;
        slope += k * (m - p * delta);
        if (!with_hessian) continue;
        if (c.size() != 0) curvature += 2.0 * k * c;
        curvature.noalias() += k * (p * delta - m) * delta.transpose();
        curvature.noalias() -= k * delta * m.transpose();
        identity += k * p;
    }
    slope = slope.cwiseProduct(inverse_length).eval();

    // Descriptor Jacobian, one column of three numbers per pair: the second
    // atom of the pair takes the opposite sign.
    const auto dof = static_cast<Eigen::Index>(3 * n_atoms_);
    Eigen::MatrixXd jacobian;
    if (with_gradient || with_hessian) {
        jacobian.setZero(pairs, dof);
        for (Eigen::Index p = 0; p < pairs; ++p) {
            const double f = here.features[p];
            const Eigen::RowVector3d along =
                -f * f * f * here.bonds.col(p).transpose();
            jacobian.block<1, 3>(p, 3 * first_[p]) = along;
            jacobian.block<1, 3>(p, 3 * second_[p]) = -along;
        }
    }
    if (with_gradient) out.gradient = jacobian.transpose() * slope;
    if (with_hessian) {
        curvature.diagonal().array() -= identity;
        const Eigen::MatrixXd scaled = inverse_length.asDiagonal() * jacobian;
        out.hessian = scaled.transpose() * curvature * scaled;
        for (Eigen::Index p = 0; p < pairs; ++p) {
            Eigen::Matrix3d bend;
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    bend(a, b) =
                        slope[p] * inverseDistanceCurvature(
                                       here.bonds.col(p), here.features[p],
                                       Eigen::Vector3d::Unit(a),
                                       Eigen::Vector3d::Unit(b));
                }
            }
            const Eigen::Index a = 3 * first_[p];
            const Eigen::Index b = 3 * second_[p];
            out.hessian.block<3, 3>(a, a) += bend;
            out.hessian.block<3, 3>(b, b) += bend;
            out.hessian.block<3, 3>(a, b) -= bend;
            out.hessian.block<3, 3>(b, a) -= bend;
        }
        out.hessian = (0.5 * (out.hessian + out.hessian.transpose())).eval();
    }
    if (with_deviation) {
        // The query is an observation with an energy row alone.
        Observation query;
        query.features = here.features;
        query.rows.resize(pairs, 0);
        Eigen::VectorXd cross(factor_.scale.size());
        Eigen::Index row = 0;
        for (std::size_t j = 0; j < fitted_observations_; ++j) {
            const Observation& o = observations_[j];
            const BlockProducts products = blockProducts(o, query, squared);
            covarianceBlock<double>(
                shapeOf(o), shapeOf(query), Reader<double>{products},
                [&](int r, int, double value) { cross[row + r] = value; });
            row += o.count();
        }
        const Eigen::VectorXd reduced = gpr::linalg::forward_solve(
            factor_.lower, factor_.scale.cwiseProduct(cross));
        out.energy_deviation = std::sqrt(
            signal_variance_ * std::max(0.0, 1.0 - reduced.squaredNorm()));
    }
    return out;
}

}  // namespace gpr
