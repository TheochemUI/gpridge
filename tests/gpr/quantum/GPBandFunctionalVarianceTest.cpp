// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "gpr/quantum/GPLineIntegralNEB.h"

using namespace gpr::quantum;
using V = Eigen::VectorXd;

namespace {
struct Checks {
    std::size_t count = 0;
    void require(bool condition, const char* message)
    {
        ++count;
        if (!condition) throw std::runtime_error(message);
    }
};

template <class Exception, class Function>
void rejects(Checks& checks, Function operation, const char* message)
{
    bool rejected = false;
    try {
        operation();
    } catch (const Exception&) {
        rejected = true;
    }
    checks.require(rejected, message);
}
gpr::AtomsConfiguration configuration()
{
    gpr::AtomsConfiguration result;
    result.atoms_mov.type.resize(1, 2);
    result.atoms_mov.type.setZero();
    result.atoms_froz_active.positions.resize(1, 0);
    result.atoms_froz_active.type.resize(1, 0);
    result.pairtype.resize(1, 1);
    result.pairtype.setZero();
    result.n_pt = 1;
    for (auto& value: result.cell)
        value = 0.;
    return result;
}

V geometry(double bond)
{
    V result = V::Zero(6);
    result[0] = .2 - .5 * bond;
    result[1] = .1;
    result[2] = -.2;
    result[3] = .2 + .5 * bond;
    result[4] = .1;
    result[5] = -.2;
    return result;
}

MassMetric metric()
{
    V masses(6);
    for (Eigen::Index i = 0; i < 6; ++i)
        masses[i] = i < 3 ? 2. : 5.;
    return MassMetric(masses, geometry(1.1));
}

PotentialEvaluation native(const V& x, const MassMetric& masses)
{
    const Eigen::Vector3d delta = x.tail(3) - x.head(3);
    const double radius = delta.norm();
    const double y = radius - 1.15;
    const double energy = .4 * y * y + .025 * y * y * y + .07 * y * y * y * y;
    const double slope = .8 * y + .075 * y * y + .28 * y * y * y;
    V gradient(6);
    gradient.head(3) = -slope * delta / radius;
    gradient.tail(3) = slope * delta / radius;
    return PotentialEvaluation{energy, masses.gradient(gradient)};
}

gpr::InputParameters parameters()
{
    gpr::InputParameters result;
    result.sigma2.value = 1e-8;
    result.jitter_sigma2.value = 1e-8;
    result.magnSigma2.value = 1.;
    result.max_iter.value = 3;
    result.report_level.value = 0;
    result.optimization_alg.value = "SCG_opt";
    return result;
}

void train(LineIntegralGPModel& model, const MassMetric& masses, Checks& checks)
{
    std::vector<V> points;
    std::vector<PotentialEvaluation> measured;
    for (int j = 0; j < 6; ++j) {
        const V x = geometry(.9 + .1 * j);
        points.push_back(masses.weighted(x));
        measured.push_back(native(x, masses));
    }
    model.refit(points, measured);
    checks.require(
        model.observations() == 6 && model.fittedObservations() == 6,
        "All six polynomial energy-gradient observations must train the GP");
}

void checkCovariance(LineIntegralGPModel& model, const V& a, const V& b,
                     Checks& checks)
{
    const V single = V::Ones(1);
    const V sum = V::Ones(2);
    V difference = sum;
    difference[1] = -1.;
    const double va = model.posteriorEnergyFunctionalVariance({a}, single);
    const double vb = model.posteriorEnergyFunctionalVariance({b}, single);
    const double vs = model.posteriorEnergyFunctionalVariance({a, b}, sum);
    const double vd =
        model.posteriorEnergyFunctionalVariance({a, b}, difference);
    checks.require(std::isfinite(va) && std::isfinite(vb) &&
                       std::isfinite(vs) && std::isfinite(vd) && va > 0. &&
                       vb > 0. && vs > 0. && vd > 0.,
                   "Distinct off-training energy functionals need finite "
                   "positive variance");
    checks.require(
        vs > va + vb && vd < va + vb,
        "Nearby queries must retain positive posterior cross covariance");
    const double tolerance = 512 * std::numeric_limits<double>::epsilon() *
                             std::max(1., vs + vd + 2 * va + 2 * vb);
    checks.require(std::abs(vs + vd - 2 * va - 2 * vb) <= tolerance,
                   "Signed band variance must satisfy the covariance "
                   "polarization identity");
    const double cancel =
        model.posteriorEnergyFunctionalVariance({a, a}, difference);
    checks.require(cancel == 0.,
                   "Identical opposite-weight queries must cancel without "
                   "observation noise");
    V weights = sum;
    weights[1] = -.3;
    const double base =
        model.posteriorEnergyFunctionalVariance({a, b}, weights);
    const double scaled =
        model.posteriorEnergyFunctionalVariance({a, b}, V(-2.25 * weights));
    checks.require(std::isfinite(base) && base > 0. && std::isfinite(scaled),
                   "A weighted off-training band must have finite positive "
                   "latent variance");
    const double scalingTolerance =
        512 * std::numeric_limits<double>::epsilon() *
        std::max(1., std::abs(scaled) + 5.0625 * base);
    checks.require(
        std::abs(scaled - 5.0625 * base) <= scalingTolerance,
        "Band variance must scale quadratically with every energy weight");
    std::cout << "Va=" << va << " Vb=" << vb << " Vsum=" << vs
              << " Vdiff=" << vd << " duplicate_difference=" << cancel << '\n';
}

void checkDomain(LineIntegralGPModel& model, const V& a, Checks& checks)
{
    checks.require(model.posteriorEnergyFunctionalVariance({}, V()) == 0.,
                   "An empty fitted energy functional must have zero variance");
    rejects<std::invalid_argument>(
        checks,
        [&] { model.posteriorEnergyFunctionalVariance({a}, V::Ones(2)); },
        "Energy weights must match the number of query geometries");
    V invalidWeight = V::Ones(1);
    invalidWeight[0] = std::numeric_limits<double>::quiet_NaN();
    rejects<std::invalid_argument>(
        checks,
        [&] { model.posteriorEnergyFunctionalVariance({a}, invalidWeight); },
        "Nonfinite functional weights must be rejected");
    rejects<std::invalid_argument>(
        checks,
        [&] {
            model.posteriorEnergyFunctionalVariance({V::Zero(5)}, V::Ones(1));
        },
        "Band queries must match the six-coordinate mass metric");
    V invalidPoint = a;
    invalidPoint[0] = std::numeric_limits<double>::infinity();
    rejects<std::invalid_argument>(
        checks,
        [&] {
            model.posteriorEnergyFunctionalVariance({invalidPoint}, V::Ones(1));
        },
        "Nonfinite mass-coordinate queries must be rejected");
}

}  // namespace

int main()
try {
    Checks checks;
    const auto masses = metric();
    LineIntegralGPModel model(parameters(), configuration(), masses);
    const V a = masses.weighted(geometry(1.7));
    const V b = masses.weighted(geometry(1.72));
    checks.require(
        model.posteriorEnergyFunctionalVariance({}, V()) == 0.,
        "An empty unfitted energy functional must have zero variance");
    rejects<std::logic_error>(
        checks,
        [&] { model.posteriorEnergyFunctionalVariance({a}, V::Ones(1)); },
        "An unfitted nonempty energy functional must require fitting");
    train(model, masses, checks);
    checkCovariance(model, a, b, checks);
    checkDomain(model, a, checks);
    std::cout << checks.count
              << " correlated band energy-functional variance checks pass\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
