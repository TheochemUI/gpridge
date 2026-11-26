// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_OPTIMIZATION_HARMONIC_PREFACTOR_H_
#define GPR_OPTIMIZATION_HARMONIC_PREFACTOR_H_

#include <Eigen/Dense>
#include <array>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "../ml/GaussianProcessRegression.h"

namespace gpr::htst {

/// Harmonic transition-state theory in the Vineyard form:
///   nu = prod_i nu_i(minimum) / prod'_i nu_i(saddle),
/// nu_i = omega_i / (2 pi), omega_i^2 the eigenvalues of the mass-weighted
/// Hessian on the vibrational complement of the projected rigid motions,
/// the primed product over the real saddle modes. Each stationary point
/// contributes one half, ln_sum = sum_i ln nu_i over its real modes, so a
/// search that finds one point reports its half and
///   ln nu = ln_sum(minimum) - ln_sum(saddle).

enum class Kind { Minimum = 0, Saddle = 1 };

enum class Status {
    Ok = 0,
    /// The refinement spent its measurement budget with the change of
    /// ln_sum or the estimated spread above the tolerance.
    NotConverged = 1,
    /// The number of negative modes is not the kind's (0 or 1), or a mode
    /// is singular: exact and scale-aware near-zero eigenvalues are neither
    /// sign.
    WrongIndex = 2,
    /// No Hessian: the model has no analytic mean Hessian or a measurement
    /// failed. Also a spectrum whose eigenvalues, frequencies or sums leave
    /// the normal double range.
    Unavailable = 3,
};

enum class Source {
    Refined = 0,
    Measured = 1,
    Stencil = 2,
    Surrogate = 3,
    Conditioned = 4,
};

struct Options {
    /// One mass per atom (coordinates / 3), or empty to use
    /// atoms.atomic_masses when present and unit masses otherwise.
    Eigen::VectorXd masses;
    bool project_translation = true;
    bool project_rotation = true;
    /// omega in the caller's frequency unit per sqrt(E / (L^2 M)) of the
    /// Hessian and mass units; 1 keeps native units. eV, Angstrom and amu
    /// to rad/s is evAngstromAmuOmega(). A positive normal double, as are
    /// the masses.
    double omega_scale = 1.0;
    /// Stop when one more measured direction moves ln_sum by less than
    /// this and no unmeasured mode's estimated ln nu spread exceeds it.
    double tolerance = 1e-3;
    /// Oracle-measured directions at most; 0 allows every vibrational mode.
    int max_measured = 0;
    /// Central-difference step of each oracle Hessian action.
    double fd_step = 1e-3;
    /// Stencil step of the GP curvature variance (0: the primitive default).
    double variance_step = 0.0;
};

[[nodiscard]] inline constexpr double evAngstromAmuOmega() noexcept
{
    // sqrt(eV / (Angstrom^2 amu)) in rad/s.
    return 9.82269385e13;
}

struct Half {
    Status status = Status::Unavailable;
    Kind kind = Kind::Minimum;
    Source source = Source::Refined;
    int n_coords = 0;
    int n_projected = 0;
    int n_modes = 0;
    int n_negative = 0;
    double ln_sum = 0.0;
    /// GP-variance estimate of the spread of ln_sum: the root-sum-square,
    /// over the positive modes with a component outside the measured
    /// directions, of sqrt(var_i) / (2 lambda_i), the standard deviation of
    /// ln nu_i from the mode's diagonal curvature variance var_i.
    /// Covariance between modes is not included.
    /// Zero for a measured Hessian. A probabilistic estimate, not a bound.
    double ln_sum_std = 0.0;
    /// abs(nu) of the unstable saddle mode; zero for a minimum.
    double imaginary_frequency = 0.0;
    /// Options::omega_scale of ln_sum and the frequencies.
    double omega_scale = 1.0;
    int oracle_calls = 0;
    int n_measured = 0;
    bool converged = false;
    /// Vibrational frequencies, ascending by eigenvalue; an unstable mode
    /// is negative (-abs(nu)). Projected rigid modes are left out.
    Eigen::VectorXd frequencies;
    /// 1 for a mode at least 99% inside the measured directions.
    std::vector<int> measured;
    /// Reason when status is Status::Unavailable, or empty.
    std::string message;
};

using GradientOracle =
    std::function<Eigen::VectorXd(const Eigen::VectorXd& position)>;

/// Apply geometry-derived projection and mass rules from `atoms` to `options`:
/// frozen atoms disable translation and rotation projection, a periodic MIC
/// cell disables rotation projection while keeping translations, and empty
/// `options.masses` inherits `atoms.atomic_masses`.
Options geometryOptions(const Options& options, const AtomsConfiguration& atoms,
                        Eigen::Index dof);

/// The half of an exact Hessian in the units of its coordinates.
Half fromHessian(const Eigen::MatrixXd& hessian, const Eigen::VectorXd& x,
                 Kind kind, const Options& options);

/// Full central difference of the oracle gradient: 2 d calls.
Half measured(const GradientOracle& oracle, const Eigen::VectorXd& x, Kind kind,
              const Options& options);

/// The GP posterior-mean Hessian, with no oracle call. converged says
/// whether every mode's estimated ln nu spread is under the tolerance.
Half surrogate(GaussianProcessRegression& gp, const Eigen::VectorXd& x,
               Kind kind, const Options& options);

/// Start from the GP posterior-mean Hessian and replace it, direction by
/// direction, by oracle Hessian actions (2 calls each) along the mode with
/// the largest estimated ln nu spread, until ln_sum settles. An empty
/// oracle is surrogate().
Half refined(GaussianProcessRegression& gp, const GradientOracle& oracle,
             const Eigen::VectorXd& x, Kind kind, const Options& options);

/// Which Hessian a search's half is built from.
enum class Mode { Refined = 0, Measured = 1, Surrogate = 2 };

/// The halves an opted-in search on this thread computes. enabled is
/// false until a caller opts in. The surrogate mode adds no oracle call.
struct SearchRequest {
    /// Prefactor post-processing is opt-in: it can add roughly 2x geometric
    /// mean wall time (and up to 12x for individual systems) without changing
    /// the NEB's oracle calls or convergence.
    bool enabled = false;
    Mode mode = Mode::Surrogate;
    Options options;
};

/// This thread's request; it persists until it is assigned again.
SearchRequest& searchRequest();

/// Consume this thread's one-shot request masses and return the request
/// for the search about to run.
SearchRequest takeSearchRequest();

/// Validate a search request's options and masses against `atoms` and `dof`
/// before a search runs. An enabled request on coordinates that are not a
/// whole number of atoms throws std::invalid_argument, masses given or not.
void validateSearchRequest(const SearchRequest& request,
                           const AtomsConfiguration& atoms, Eigen::Index dof);

/// Reactant, saddle and product, indexed as gpr_htst_point_t. An empty
/// slot is a point the search did not compute.
using SearchHalves = std::array<std::optional<Half>, 3>;

/// The halves of the last search on this thread.
SearchHalves& lastSearchHalves();

/// The oracle evaluations of a search, in the coordinates its GP models.
/// add() may be called from several threads.
class EvaluationRecord {
public:
    void add(const Eigen::VectorXd& position, double energy,
             const Eigen::VectorXd& gradient);

    /// Up to `rows` evaluations nearest x, nearest first.
    [[nodiscard]] Observation nearest(const Eigen::VectorXd& x,
                                      std::size_t rows) const;

private:
    mutable std::mutex mutex_;
    std::vector<Eigen::VectorXd> positions_;
    std::vector<double> energies_;
    std::vector<Eigen::VectorXd> gradients_;
};

/// One half at x from a finished search. A measured stencil Hessian is
/// used when given; otherwise MEASURED differentiates the oracle, and the
/// other modes fit a GP with `params` on the record's evaluations nearest x.
/// A half that cannot be formed is returned with Status::Unavailable.
Half searchHalf(const EvaluationRecord& record, const Eigen::VectorXd& x,
                Kind kind, const InputParameters& params,
                const AtomsConfiguration& atoms, const GradientOracle& oracle,
                const SearchRequest& request,
                const Eigen::MatrixXd* stencil_hessian = nullptr);

/// The GP settings of gpr_model_config_defaults, used by searches that
/// carry no GP configuration of their own.
InputParameters searchParameters();

/// The minimizer's half at its result x: searchHalf with searchParameters().
Half minimumHalf(const EvaluationRecord& record, const Eigen::VectorXd& x,
                 const AtomsConfiguration& atoms, const GradientOracle& oracle,
                 const SearchRequest& request);

/// Central-difference Hessian of an index stencil: the center, then the
/// +h and -h displacements along each coordinate, as columns (or rows) of
/// `gradients`. Empty when the stencil does not have that shape.
[[nodiscard]] Eigen::MatrixXd stencilHessian(const Eigen::MatrixXd& positions,
                                             const Eigen::MatrixXd& gradients,
                                             double step);

/// The halves of a band: its endpoints as minima, and the stencil center
/// with its measured Hessian as the saddle when the search measured one,
/// the climbing image otherwise.
SearchHalves bandHalves(
    const EvaluationRecord& record, const Eigen::VectorXd& initial,
    const Eigen::VectorXd& final_state, const Eigen::VectorXd& climbing,
    const Eigen::MatrixXd& stencil_positions,
    const Eigen::MatrixXd& stencil_gradients, double stencil_step,
    const InputParameters& params, const AtomsConfiguration& atoms,
    const GradientOracle& oracle, const SearchRequest& request);

}  // namespace gpr::htst

#endif
