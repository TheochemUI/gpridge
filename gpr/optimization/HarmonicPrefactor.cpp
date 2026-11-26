// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "HarmonicPrefactor.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "../auxiliary/MinImage.h"
#include "../ml/PosteriorDerivatives.h"
#include "MeasuredCurvatureSpectrum.h"
#include "PhysicalCurvatureBasis.h"
#include "StencilIndex.h"

namespace gpr::htst {
namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

struct Spectrum {
    Eigen::VectorXd eigenvalues;
    /// Cartesian direction of each mode, M^{-1/2} times the unit
    /// mass-weighted mode, so eigenvalue_i = u_i^T H u_i.
    Eigen::MatrixXd directions;
    int n_projected = 0;
    /// False when the mass-weighted Hessian overflows the double range.
    bool finite = true;
};

/// A positive scale that keeps every significant bit: subnormal values
/// carry too few to scale a Hessian or a frequency.
bool normalPositive(double value)
{
    return value > 0.0 && std::isnormal(value);
}

Eigen::VectorXd coordinateMasses(const Eigen::VectorXd& x,
                                 const Options& options)
{
    const Eigen::Index dof = x.size();
    if (options.masses.size() == 0) return Eigen::VectorXd::Ones(dof);
    if (dof % 3 != 0 || options.masses.size() * 3 != dof ||
        !options.masses.unaryExpr(&normalPositive).all())
        throw std::invalid_argument(
            "HTST needs one positive mass per atom of the coordinates, "
            "each a normal double");
    Eigen::VectorXd out(dof);
    for (Eigen::Index k = 0; k < dof; ++k)
        out(k) = options.masses(k / 3);
    return out;
}

void validate(const Eigen::VectorXd& x, const Options& options)
{
    if (x.size() == 0 || !x.allFinite())
        throw std::invalid_argument("HTST needs a finite point");
    if ((options.project_translation || options.project_rotation) &&
        x.size() % 3 != 0)
        throw std::invalid_argument(
            "rigid-mode projection needs 3N coordinates");
    if (!normalPositive(options.omega_scale) || !(options.tolerance > 0.0) ||
        !std::isfinite(options.tolerance) || !(options.fd_step > 0.0) ||
        !std::isfinite(options.fd_step) || options.max_measured < 0 ||
        !std::isfinite(options.variance_step))
        throw std::invalid_argument("invalid HTST option");
}

Spectrum spectrum(const Eigen::MatrixXd& hessian, const Eigen::VectorXd& x,
                  const Options& options)
{
    const Eigen::Index dof = x.size();
    const Eigen::VectorXd mass = coordinateMasses(x, options);
    const Eigen::VectorXd inverse_root = mass.cwiseSqrt().cwiseInverse();

    // Rigid motions in mass-weighted coordinates.
    Eigen::MatrixXd basis = Eigen::MatrixXd::Identity(dof, dof);
    int projected = 0;
    if (options.project_translation && options.project_rotation) {
        const Eigen::Index atoms = dof / 3;
        Eigen::VectorXd atomic_masses(atoms);
        for (Eigen::Index a = 0; a < atoms; ++a)
            atomic_masses(a) = mass(3 * a);
        basis = optim::vibrationalComplement(x, atomic_masses);
        projected = static_cast<int>(dof - basis.cols());
    } else if (options.project_translation || options.project_rotation) {
        const Eigen::Index atoms = dof / 3;
        Eigen::VectorXd atomic_masses(atoms);
        for (Eigen::Index a = 0; a < atoms; ++a)
            atomic_masses(a) = mass(3 * a);
        const Eigen::MatrixXd all_rigid =
            optim::massWeightedRigidMotions(x, atomic_masses);
        const Eigen::MatrixXd rigid = options.project_translation
                                          ? all_rigid.leftCols<3>()
                                          : all_rigid.rightCols<3>();
        const Eigen::JacobiSVD<Eigen::MatrixXd> svd(rigid, Eigen::ComputeFullU);
        const auto& values = svd.singularValues();
        const double cut = 1e-10 * std::max(values.size() ? values(0) : 0.0,
                                            std::numeric_limits<double>::min());
        for (Eigen::Index k = 0; k < values.size(); ++k)
            if (values(k) > cut) ++projected;
        basis = svd.matrixU().rightCols(dof - projected);
    }
    Spectrum out;
    out.n_projected = projected;
    if (basis.cols() == 0) return out;
    const Eigen::MatrixXd weighted = inverse_root.asDiagonal() *
                                     (0.5 * (hessian + hessian.transpose())) *
                                     inverse_root.asDiagonal();
    Eigen::MatrixXd block = basis.transpose() * weighted * basis;
    block = (0.5 * (block + block.transpose())).eval();
    if (!block.allFinite()) {
        out.finite = false;
        out.eigenvalues = Eigen::VectorXd::Constant(
            block.rows(), std::numeric_limits<double>::quiet_NaN());
        return out;
    }
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(block);
    if (solver.info() != Eigen::Success)
        throw std::runtime_error("HTST eigensolve failed");
    out.eigenvalues = solver.eigenvalues();
    out.directions =
        inverse_root.asDiagonal() * (basis * solver.eigenvectors());
    return out;
}

double zeroCutoff(const Spectrum& s, Eigen::Index dof)
{
    return 64.0 * std::numeric_limits<double>::epsilon() *
           static_cast<double>(std::max<Eigen::Index>(1, dof)) *
           s.eigenvalues.cwiseAbs().maxCoeff();
}

Half unavailableHalf(Kind kind, Source source, Eigen::Index n_coords,
                     double omega_scale, std::string message)
{
    Half half;
    half.status = Status::Unavailable;
    half.kind = kind;
    half.source = source;
    half.n_coords = static_cast<int>(n_coords);
    half.omega_scale = omega_scale;
    half.message = std::move(message);
    return half;
}

/// Turn the half of the last completed round into Unavailable while keeping
/// what that round measured.
void markUnavailable(Half& half, int calls, Eigen::Index measured_directions,
                     std::string message)
{
    half.status = Status::Unavailable;
    half.converged = false;
    half.oracle_calls = calls;
    half.n_measured = static_cast<int>(measured_directions);
    half.message = std::move(message);
}

/// ln_sum, frequencies and index of a spectrum. `ln_sum_std` is the
/// root-sum-square, over the positive modes with a component outside the
/// measured directions, of sqrt(var_i) / (2 lambda_i): the standard
/// deviation of ln nu_i from the mode's diagonal curvature variance var_i.
/// Covariance between modes is not included.
///
/// ln nu_i = ln(abs(lambda_i)) / 2 + ln(omega_scale / 2 pi) is summed in log
/// space, so no square root or product of scales overflows before the log.
/// A half whose eigenvalues, frequencies or sums leave the normal double
/// range is Unavailable: a subnormal eigenvalue or frequency has lost its
/// significant bits, and an infinite one has no value at all.
Half summarize(const Spectrum& s, const Eigen::VectorXd& x, Kind kind,
               const Options& options, double ln_sum_std)
{
    Half half;
    half.kind = kind;
    half.n_coords = static_cast<int>(x.size());
    half.n_projected = s.n_projected;
    half.omega_scale = options.omega_scale;
    const Eigen::Index modes = s.eigenvalues.size();
    const auto unavailable = [&half](const char* message) {
        half.status = Status::Unavailable;
        half.message = message;
        half.frequencies.resize(0);
        half.n_negative = 0;
        half.n_modes = 0;
        half.ln_sum = 0.0;
        half.ln_sum_std = 0.0;
        half.imaginary_frequency = 0.0;
        return half;
    };
    if (modes == 0)
        return unavailable(
            "no vibrational modes remain after rigid projection");
    if (!s.finite)
        return unavailable(
            "the mass-weighted Hessian overflows the double range");
    if (!s.eigenvalues.allFinite())
        return unavailable("Hessian eigenvalues are not finite");
    const double ln_scale = std::log(options.omega_scale) - std::log(kTwoPi);
    half.frequencies.resize(modes);
    const double zero_cut = zeroCutoff(s, x.size());
    double ln_sum = 0.0;
    int negative = 0, real = 0;
    for (Eigen::Index i = 0; i < modes; ++i) {
        const double value = s.eigenvalues(i);
        // Exact and scale-aware near-zero eigenvalues are neither sign.
        // A numerical sign flip must not count as the saddle mode, and a
        // stored frequency of zero is +0.
        if (std::abs(value) <= zero_cut) {
            half.frequencies(i) = 0.0;
            continue;
        }
        if (!std::isnormal(value))
            return unavailable(
                "a Hessian eigenvalue is subnormal and has lost its "
                "significant bits");
        const double ln_frequency = 0.5 * std::log(std::abs(value)) + ln_scale;
        const double frequency = std::exp(ln_frequency);
        if (!std::isfinite(frequency))
            return unavailable(
                "a vibrational frequency overflows the double range at this "
                "omega_scale");
        if (!std::isnormal(frequency))
            return unavailable(
                "a vibrational frequency underflows the normal double range "
                "at this omega_scale");
        if (value < 0.0) {
            half.frequencies(i) = -frequency;
            ++negative;
            if (negative == 1 && kind == Kind::Saddle)
                half.imaginary_frequency = frequency;
            continue;
        }
        half.frequencies(i) = frequency;
        ln_sum += ln_frequency;
        ++real;
    }
    if (!std::isfinite(ln_sum))
        return unavailable("ln_sum overflows the double range");
    if (!std::isfinite(ln_sum_std) || ln_sum_std < 0.0)
        return unavailable(
            "the estimated spread of ln_sum is not finite in double "
            "precision");
    half.n_negative = negative;
    half.n_modes = real;
    half.ln_sum = ln_sum;
    half.ln_sum_std = ln_sum_std;
    const int expected = kind == Kind::Saddle ? 1 : 0;
    half.status = negative == expected && real + negative == modes
                      ? Status::Ok
                      : Status::WrongIndex;
    if (kind == Kind::Minimum) half.imaginary_frequency = 0.0;
    half.measured.assign(static_cast<std::size_t>(modes), 0);
    return half;
}

Eigen::VectorXd centralAction(const GradientOracle& oracle,
                              const Eigen::VectorXd& x,
                              const Eigen::VectorXd& direction, double step)
{
    const Eigen::VectorXd plus = oracle(x + step * direction);
    const Eigen::VectorXd minus = oracle(x - step * direction);
    if (plus.size() != x.size() || minus.size() != x.size() ||
        !plus.allFinite() || !minus.allFinite())
        throw std::runtime_error("oracle gradient is not finite");
    return (plus - minus) / (2.0 * step);
}

}  // namespace

/// Frozen atoms anchor the system, so neither translations nor rotations are
/// projected. A periodic cell keeps translations and drops rotations. This
/// is the rule physicalCurvatureBasis already uses. When options.masses is
/// empty and atoms carries atomic_masses, movingAtomicMasses validates and
/// selects the moving atoms' masses.
Options geometryOptions(const Options& options, const AtomsConfiguration& atoms,
                        Eigen::Index dof)
{
    Options out = options;
    const bool anchored = atoms.atoms_froz_active.positions.size() > 0 ||
                          atoms.atoms_froz_inactive.positions.size() > 0 ||
                          (atoms.is_frozen.array() == FROZEN_ATOM).any();
    if (anchored) {
        out.project_translation = false;
        out.project_rotation = false;
    } else if (gpr::geometry::cellIsMicLattice(atoms.cell)) {
        out.project_rotation = false;
    }
    if (out.masses.size() == 0 && atoms.atomic_masses.size() > 0) {
        if (dof <= 0 || dof % 3 != 0)
            throw std::invalid_argument(
                "HTST needs one positive mass per atom of the coordinates");
        out.masses = optim::movingAtomicMasses(atoms, dof / 3);
    }
    return out;
}

Half fromHessian(const Eigen::MatrixXd& hessian, const Eigen::VectorXd& x,
                 Kind kind, const Options& options)
{
    validate(x, options);
    (void)coordinateMasses(x, options);
    if (hessian.rows() != x.size() || hessian.cols() != x.size() ||
        !hessian.allFinite())
        throw std::invalid_argument("HTST needs a finite d x d Hessian");
    Half half = summarize(spectrum(hessian, x, options), x, kind, options, 0.0);
    half.source = Source::Measured;
    if (half.status != Status::Unavailable) {
        half.converged = true;
        std::fill(half.measured.begin(), half.measured.end(), 1);
        half.n_measured = static_cast<int>(half.measured.size());
    }
    return half;
}

Half measured(const GradientOracle& oracle, const Eigen::VectorXd& x, Kind kind,
              const Options& options)
{
    validate(x, options);
    (void)coordinateMasses(x, options);
    const Eigen::Index dof = x.size();
    Eigen::MatrixXd hessian(dof, dof);
    for (Eigen::Index j = 0; j < dof; ++j)
        hessian.col(j) = centralAction(oracle, x, Eigen::VectorXd::Unit(dof, j),
                                       options.fd_step);
    Half half = fromHessian(hessian, x, kind, options);
    half.oracle_calls = static_cast<int>(2 * dof);
    return half;
}

Half surrogate(GaussianProcessRegression& gp, const Eigen::VectorXd& x,
               Kind kind, const Options& options)
{
    return refined(gp, GradientOracle{}, x, kind, options);
}

Half refined(GaussianProcessRegression& gp, const GradientOracle& oracle,
             const Eigen::VectorXd& x, Kind kind, const Options& raw_options)
{
    const Options options =
        geometryOptions(raw_options, gp.getAtomsConfig(), x.size());
    validate(x, options);
    (void)coordinateMasses(x, options);
    const Eigen::Index dof = x.size();
    Eigen::MatrixXd fixed_hessian;
    if (gp.findConditionedHessian(x, fixed_hessian)) {
        Half half = fromHessian(fixed_hessian, x, kind, options);
        half.source = Source::Conditioned;
        return half;
    }
    std::vector<Eigen::MatrixXd> hessians;
    const auto report =
        posterior::meanHessians(gp, x.transpose(), {}, hessians);
    if (!report.ok()) {
        if (report.status == posterior::DerivativeStatus::InvalidArgument)
            throw std::invalid_argument(report.message);
        return unavailableHalf(kind,
                               oracle ? Source::Refined : Source::Surrogate,
                               dof, options.omega_scale, report.message);
    }
    if (hessians.empty())
        return unavailableHalf(
            kind, oracle ? Source::Refined : Source::Surrogate, dof,
            options.omega_scale, "posterior returned no Hessian");
    const Eigen::MatrixXd surrogate_hessian = hessians[0];
    posterior::DerivativeOptions variance_options;
    variance_options.variance_step = options.variance_step;

    Eigen::MatrixXd S(dof, 0), W(dof, 0);
    Eigen::MatrixXd corrected = surrogate_hessian;
    int calls = 0;
    double previous = std::numeric_limits<double>::quiet_NaN();
    Half half;
    for (int round = 0;; ++round) {
        const Spectrum s = spectrum(corrected, x, options);
        const Eigen::Index modes = s.eigenvalues.size();
        // No vibrational complement leaves an empty spectrum. summarize
        // reports that; reducing the empty vector is undefined.
        if (modes == 0 || !s.finite || !s.eigenvalues.allFinite()) {
            half = summarize(s, x, kind, options, 0.0);
            half.n_measured = static_cast<int>(S.cols());
            half.oracle_calls = calls;
            half.source = oracle ? Source::Refined : Source::Surrogate;
            break;
        }
        const int budget =
            options.max_measured > 0
                ? std::min<int>(options.max_measured, static_cast<int>(modes))
                : static_cast<int>(modes);

        // Unmeasured part of each mode and the GP spread of its curvature.
        Eigen::MatrixXd outside = s.directions;
        if (S.cols() > 0) outside -= S * (S.transpose() * s.directions);
        Eigen::VectorXd spread = Eigen::VectorXd::Zero(modes);
        std::vector<int> inside(static_cast<std::size_t>(modes), 0);
        std::vector<Eigen::Index> open;
        for (Eigen::Index i = 0; i < modes; ++i) {
            const double total = s.directions.col(i).squaredNorm();
            const double out = outside.col(i).squaredNorm();
            if (out <= 0.01 * total) inside[static_cast<std::size_t>(i)] = 1;
            if (out > 1e-16 * total) open.push_back(i);
        }
        const double zero_cut = zeroCutoff(s, dof);
        double ln_sum_std = 0.0;
        if (!open.empty()) {
            const Eigen::Index count = static_cast<Eigen::Index>(open.size());
            // Unit query directions keep the variance in range for any mass
            // scale; var(o^T H o) = norm(o)^4 var(u^T H u) for o = norm(o) u.
            Eigen::MatrixXd block(count, dof);
            Eigen::VectorXd norms(count);
            for (Eigen::Index k = 0; k < count; ++k) {
                const auto column =
                    outside.col(open[static_cast<std::size_t>(k)]);
                norms(k) = column.stableNorm();
                block.row(k) = (column / norms(k)).transpose();
            }
            std::vector<Eigen::VectorXd> variance;
            const auto status = posterior::hessianBilinearVariances(
                gp, x.transpose(), {block}, variance_options, variance);
            if (!status.ok()) {
                half = summarize(s, x, kind, options, 0.0);
                half.measured = inside;
                half.n_measured = static_cast<int>(S.cols());
                half.oracle_calls = calls;
                half.source = oracle ? Source::Refined : Source::Surrogate;
                half.status = Status::Unavailable;
                half.message = status.message;
                break;
            }
            const Eigen::VectorXd& diagonal = variance[0];
            // sqrt(var_i) / (2 lambda_i) in log space: neither the fourth
            // power of norm(o) nor 1 / lambda_i^2 is formed.
            Eigen::VectorXd terms = Eigen::VectorXd::Zero(count);
            for (Eigen::Index k = 0; k < count; ++k) {
                const Eigen::Index i = open[static_cast<std::size_t>(k)];
                const double ln_root = std::log(0.5) +
                                       0.5 * std::log(diagonal(k)) +
                                       2.0 * std::log(norms(k));
                spread(i) = std::exp(
                    ln_root -
                    std::log(std::max(std::abs(s.eigenvalues(i)),
                                      std::numeric_limits<double>::min())));
                if (s.eigenvalues(i) > zero_cut)
                    terms(k) = std::exp(ln_root - std::log(s.eigenvalues(i)));
            }
            ln_sum_std = terms.stableNorm();
        }
        half = summarize(s, x, kind, options, ln_sum_std);
        half.measured = inside;
        half.n_measured = static_cast<int>(S.cols());
        half.oracle_calls = calls;
        half.source = oracle ? Source::Refined : Source::Surrogate;
        if (half.status == Status::Unavailable) break;

        double widest = 0.0;
        Eigen::Index pick = -1;
        for (const Eigen::Index i: open)
            if (spread(i) > widest || pick < 0) {
                widest = spread(i);
                pick = i;
            }
        if (round > 0 && std::abs(half.ln_sum - previous) < options.tolerance &&
            widest < options.tolerance && half.ln_sum_std < options.tolerance) {
            half.converged = true;
            break;
        }
        if (!oracle) {
            half.source = Source::Surrogate;
            half.converged = widest < options.tolerance &&
                             half.ln_sum_std < options.tolerance;
            break;
        }
        if (pick < 0 || S.cols() >= budget || S.cols() >= dof) {
            // Every vibrational direction measured is the measured Hessian.
            half.converged = S.cols() >= static_cast<Eigen::Index>(modes);
            break;
        }
        Eigen::VectorXd direction = outside.col(pick);
        for (int pass = 0; pass < 2 && S.cols() > 0; ++pass)
            direction -= S * (S.transpose() * direction);
        direction.normalize();
        if (!direction.allFinite() ||
            std::abs(direction.squaredNorm() - 1.0) > 1e-8) {
            markUnavailable(half, calls, S.cols(),
                            "no independent direction is left to measure");
            break;
        }
        const Eigen::VectorXd action =
            centralAction(oracle, x, direction, options.fd_step);
        calls += 2;
        S.conservativeResize(Eigen::NoChange, S.cols() + 1);
        W.conservativeResize(Eigen::NoChange, W.cols() + 1);
        S.col(S.cols() - 1) = direction;
        W.col(W.cols() - 1) = action;

        // Exact on span(S), the surrogate on its complement. An empty
        // result means the measured actions were not finite or S lost
        // orthonormality; the spectrum of a 0 x 0 matrix is not a half.
        corrected = optim::completeMeasuredHessian(surrogate_hessian, S, W);
        if (corrected.rows() != dof || corrected.cols() != dof) {
            markUnavailable(half, calls, S.cols(),
                            "measured Hessian actions are not finite or the "
                            "measured directions lost orthonormality");
            break;
        }
        previous = half.ln_sum;
    }
    if (half.status == Status::Ok && !half.converged && oracle)
        half.status = Status::NotConverged;
    return half;
}

SearchRequest& searchRequest()
{
    thread_local SearchRequest request;
    return request;
}

SearchRequest takeSearchRequest()
{
    SearchRequest& current = searchRequest();
    SearchRequest out = current;
    current.options.masses.resize(0);
    return out;
}

void validateSearchRequest(const SearchRequest& request,
                           const AtomsConfiguration& atoms, Eigen::Index dof)
{
    if (!request.enabled) return;
    if (dof <= 0 || dof % 3 != 0) {
        searchRequest() = SearchRequest{};
        throw std::invalid_argument(
            "prefactor requests need coordinates for a whole number of atoms");
    }
    Options effective;
    try {
        effective = geometryOptions(request.options, atoms, dof);
    } catch (...) {
        searchRequest() = SearchRequest{};
        throw;
    }
    if (!normalPositive(effective.omega_scale) ||
        !(effective.tolerance > 0.0) || !std::isfinite(effective.tolerance) ||
        !(effective.fd_step > 0.0) || !std::isfinite(effective.fd_step) ||
        effective.max_measured < 0 || !std::isfinite(effective.variance_step)) {
        searchRequest() = SearchRequest{};
        throw std::invalid_argument("invalid HTST option");
    }
    if (effective.masses.size() > 0) {
        if (dof <= 0 || dof % 3 != 0 || effective.masses.size() * 3 != dof ||
            !effective.masses.unaryExpr(&normalPositive).all()) {
            searchRequest() = SearchRequest{};
            throw std::invalid_argument(
                "HTST needs one positive mass per atom of the coordinates, "
                "each a normal double");
        }
    }
}

SearchHalves& lastSearchHalves()
{
    thread_local SearchHalves halves;
    return halves;
}

void EvaluationRecord::add(const Eigen::VectorXd& position, double energy,
                           const Eigen::VectorXd& gradient)
{
    std::lock_guard<std::mutex> lock(mutex_);
    positions_.push_back(position);
    energies_.push_back(energy);
    gradients_.push_back(gradient);
}

Observation EvaluationRecord::nearest(const Eigen::VectorXd& x,
                                      std::size_t rows) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::size_t> order;
    std::vector<double> distance(positions_.size(), 0.0);
    for (std::size_t i = 0; i < positions_.size(); ++i) {
        if (positions_[i].size() != x.size()) continue;
        order.push_back(i);
        distance[i] = (positions_[i] - x).squaredNorm();
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) {
                         return distance[a] < distance[b];
                     });
    if (order.size() > rows) order.resize(rows);
    Observation obs;
    const auto n = static_cast<Eigen::Index>(order.size());
    obs.R.resize(n, x.size());
    obs.E.resize(n, 1);
    obs.G.resize(n, x.size());
    for (Eigen::Index k = 0; k < n; ++k) {
        const std::size_t row = order[static_cast<std::size_t>(k)];
        obs.R.row(k) = positions_[row].transpose();
        obs.E(k, 0) = energies_[row];
        obs.G.row(k) = gradients_[row].transpose();
    }
    return obs;
}

namespace {

constexpr std::size_t kSearchHalfRows = 40;

}  // namespace

Half searchHalf(const EvaluationRecord& record, const Eigen::VectorXd& x,
                Kind kind, const InputParameters& params,
                const AtomsConfiguration& atoms, const GradientOracle& oracle,
                const SearchRequest& request,
                const Eigen::MatrixXd* stencil_hessian)
{
    const Source requested_source =
        stencil_hessian
            ? Source::Stencil
            : (request.mode == Mode::Measured
                   ? Source::Measured
                   : (request.mode == Mode::Refined ? Source::Refined
                                                    : Source::Surrogate));
    const double scale = request.options.omega_scale;
    try {
        const Options options =
            geometryOptions(request.options, atoms, x.size());
        validate(x, options);
        (void)coordinateMasses(x, options);
        if (stencil_hessian) {
            Half half = fromHessian(*stencil_hessian, x, kind, options);
            half.source = Source::Stencil;
            return half;
        }
        if (request.mode == Mode::Measured) {
            if (!oracle)
                return unavailableHalf(kind, requested_source, x.size(), scale,
                                       "measured prefactor requires an oracle");
            return measured(oracle, x, kind, options);
        }
        const Observation obs = record.nearest(x, kSearchHalfRows);
        if (obs.R.rows() == 0)
            return unavailableHalf(kind, requested_source, x.size(), scale,
                                   "no evaluations near stationary point");
        GaussianProcessRegression gp;
        gp.initialize(params, atoms);
        gp.setUseZBLPriorMean(false);
        gp.setUseFFPriorMean(false);
        gp.setHyperparameters(obs, atoms);
        gp.optimize(obs);
        if (!gp.isDecomposedSuccessfully())
            return unavailableHalf(kind, requested_source, x.size(), scale,
                                   "GP Cholesky decomposition failed");
        return request.mode == Mode::Refined
                   ? refined(gp, oracle, x, kind, options)
                   : surrogate(gp, x, kind, options);
    } catch (const std::bad_alloc&) {
        return unavailableHalf(kind, requested_source, x.size(), scale,
                               "prefactor allocation failed");
    } catch (const std::exception& error) {
        return unavailableHalf(kind, requested_source, x.size(), scale,
                               error.what());
    } catch (...) {
        return unavailableHalf(kind, requested_source, x.size(), scale,
                               "prefactor computation failed");
    }
}

InputParameters searchParameters()
{
    InputParameters params;
    params.gp_sigma2.value = 1e-4;
    params.jitter_sigma2.value = 1e-4;
    params.sigma2.value = 1e-4;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.prior_mu.value = 0.0;
    params.prior_nu.value = 20.0;
    params.prior_s2.value = 1.0;
    params.max_iter.value = 400;
    params.tolerance_func.value = 1e-3;
    params.tolerance_sol.value = 1e-3;
    params.report_level.value = 0;
    params.optimization_alg.value = "SCG_opt";
    return params;
}

Half minimumHalf(const EvaluationRecord& record, const Eigen::VectorXd& x,
                 const AtomsConfiguration& atoms, const GradientOracle& oracle,
                 const SearchRequest& request)
{
    return searchHalf(record, x, Kind::Minimum, searchParameters(), atoms,
                      oracle, request);
}

Eigen::MatrixXd stencilHessian(const Eigen::MatrixXd& positions,
                               const Eigen::MatrixXd& gradients, double step)
{
    const Eigen::Index dof = positions.rows();
    if (dof == 0 || positions.cols() != 2 * dof + 1 || !std::isfinite(step) ||
        !(step > 0.0) || !positions.allFinite() || !gradients.allFinite())
        return {};
    const bool by_column =
        gradients.rows() == dof && gradients.cols() == 2 * dof + 1;
    const bool by_row =
        gradients.rows() == 2 * dof + 1 && gradients.cols() == dof;
    if (!by_column && !by_row) return {};
    const Eigen::VectorXd center = positions.col(0);
    const double tol = std::max(
        1e-9 * step, 64.0 * std::numeric_limits<double>::epsilon() *
                         std::max(1.0, center.cwiseAbs().maxCoeff() + step));
    for (Eigen::Index j = 0; j < dof; ++j) {
        Eigen::VectorXd expected_plus = center;
        expected_plus(j) += step;
        Eigen::VectorXd expected_minus = center;
        expected_minus(j) -= step;
        if ((positions.col(2 * j + 1) - expected_plus)
                    .lpNorm<Eigen::Infinity>() > tol ||
            (positions.col(2 * j + 2) - expected_minus)
                    .lpNorm<Eigen::Infinity>() > tol)
            return {};
    }
    const auto gradient = [&](Eigen::Index k) -> Eigen::VectorXd {
        return by_column ? Eigen::VectorXd(gradients.col(k))
                         : Eigen::VectorXd(gradients.row(k).transpose());
    };
    Eigen::MatrixXd hessian(dof, dof);
    for (Eigen::Index j = 0; j < dof; ++j)
        hessian.col(j) =
            (gradient(2 * j + 1) - gradient(2 * j + 2)) / (2.0 * step);
    return hessian;
}

SearchHalves bandHalves(
    const EvaluationRecord& record, const Eigen::VectorXd& initial,
    const Eigen::VectorXd& final_state, const Eigen::VectorXd& climbing,
    const Eigen::MatrixXd& stencil_positions,
    const Eigen::MatrixXd& stencil_gradients, double stencil_step,
    const InputParameters& params, const AtomsConfiguration& atoms,
    const GradientOracle& oracle, const SearchRequest& request)
{
    SearchHalves halves;
    halves[0] = searchHalf(record, initial, Kind::Minimum, params, atoms,
                           oracle, request);
    const Eigen::MatrixXd stencil =
        stencil_positions.rows() == initial.size()
            ? stencilHessian(stencil_positions, stencil_gradients, stencil_step)
            : Eigen::MatrixXd();
    if (stencil.size() > 0)
        halves[1] = searchHalf(record, stencil_positions.col(0), Kind::Saddle,
                               params, atoms, oracle, request, &stencil);
    else if (climbing.size() == initial.size())
        halves[1] = searchHalf(record, climbing, Kind::Saddle, params, atoms,
                               oracle, request);
    halves[2] = searchHalf(record, final_state, Kind::Minimum, params, atoms,
                           oracle, request);
    return halves;
}

}  // namespace gpr::htst
