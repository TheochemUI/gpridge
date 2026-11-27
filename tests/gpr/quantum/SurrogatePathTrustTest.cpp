// SPDX-License-Identifier: MIT
#include <iostream>
#include <limits>

#include "gpr/quantum/SurrogatePathTrust.h"

using namespace gpr::quantum;
using V = Eigen::VectorXd;

namespace {
std::size_t checks{};
void check(bool condition, const char* message)
{
    ++checks;
    if (!condition) throw std::runtime_error(message);
}
void near(double actual, double expected, const char* message)
{
    check(std::abs(actual - expected) < 1e-13, message);
}
template <class Operation>
void rejects(Operation operation, const char* message)
{
    bool rejected = false;
    try {
        operation();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, message);
}
PotentialPathResult reflected(std::initializer_list<double> half)
{
    PotentialPathResult result;
    for (double value: half)
        result.fullGradient.push_back(V::Constant(1, value));
    for (auto j = result.fullGradient.size(); j > 0; --j)
        result.fullGradient.push_back(result.fullGradient[j - 1]);
    for (const auto& value: result.fullGradient)
        result.fullForce = std::max(result.fullForce, value.norm());
    return result;
}
}  // namespace

int main()
{
    try {
        const auto current = reflected({1., 1.});
        const auto trial = reflected({1.1, 0.});
        near(surrogatePathResidualMerit(current), 2.,
             "Full reflected merit must equal the stacked half squared norm");
        near(surrogatePathResidualMerit(trial), 1.21,
             "Every reflected residual must contribute with weight one half");
        check(trial.fullForce > current.fullForce,
              "Counterexample must increase maximum bead force");
        const auto consistent = assessSurrogatePathTrust(
            current, trial, current, trial, 4., 12., false, true);
        check(consistent.accepted && consistent.agreementDefined,
              "An exact model must accept native squared-residual progress");
        near(consistent.agreementRatio, 1.,
             "Exact model agreement must have unit ratio");
        near(consistent.actualReduction, .79,
             "Actual reduction must use the native full-ring merit");
        near(consistent.predictedReduction, .79,
             "Predicted reduction must use the model full-ring merit");
        near(consistent.nextRadius, 4.,
             "Interior exact-model steps must preserve the trust radius");
        check(!current.converged && !trial.converged &&
                  !current.fullStationarityQualified &&
                  !trial.fullStationarityQualified,
              "Merit progress cannot alter caller-owned stationarity flags");

        const auto rejected =
            assessSurrogatePathTrust(2., 3., 2., 1., 4., 12., true, true);
        check(!rejected.accepted && rejected.agreementDefined,
              "Native merit increases must be rejected despite model descent");
        near(rejected.agreementRatio, -1.,
             "A native increase must produce negative model agreement");
        near(rejected.nextRadius, 2.,
             "Native rejection must contract the trust radius");
        const auto unchanged =
            assessSurrogatePathTrust(2., 2., 2., 1., 4., 12., false, true);
        check(!unchanged.accepted,
              "Zero native reduction cannot qualify progress");
        near(unchanged.nextRadius, 2.,
             "Zero-reduction rejection must contract the trust radius");

        const auto poor =
            assessSurrogatePathTrust(2., 1.875, 2., 1., 4., 12., true, true);
        check(poor.accepted,
              "Positive feasible native reduction must be accepted");
        near(poor.agreementRatio, .125,
             "Agreement must compare measured and predicted reductions");
        near(poor.nextRadius, 2.,
             "Poor model agreement must shrink even an accepted radius");
        const auto boundary =
            assessSurrogatePathTrust(2., 1., 2., 1., 4., 12., true, true);
        near(boundary.nextRadius, 8.,
             "Accurate boundary steps must grow the trust radius");
        const auto capped =
            assessSurrogatePathTrust(2., 1., 2., 1., 4., 6., true, true);
        near(capped.nextRadius, 6.,
             "Boundary growth must respect the caller's maximum radius");
        const auto infeasible =
            assessSurrogatePathTrust(2., 1., 2., 1., 4., 12., true, false);
        check(
            !infeasible.accepted,
            "Infeasible native candidates cannot be accepted despite descent");
        near(infeasible.nextRadius, 2.,
             "Infeasible rejection must shrink the trust radius");

        const auto noPrediction =
            assessSurrogatePathTrust(2., 1., 2., 2., 4., 12., true, true);
        check(noPrediction.accepted && !noPrediction.agreementDefined,
              "Native progress is independent of an undefined model ratio");
        near(noPrediction.nextRadius, 4.,
             "Undefined agreement cannot justify radius growth");
        const auto negativePrediction =
            assessSurrogatePathTrust(2., 1., 2., 3., 4., 12., true, true);
        check(
            negativePrediction.accepted && !negativePrediction.agreementDefined,
            "Nonpositive predicted reduction must leave agreement undefined");
        const auto quarter =
            assessSurrogatePathTrust(4., 3., 4., 0., 4., 12., true, true);
        near(
            quarter.nextRadius, 4.,
            "The contraction threshold must remain strictly below one quarter");
        const auto threeQuarters =
            assessSurrogatePathTrust(4., 1., 4., 0., 4., 12., true, true);
        near(threeQuarters.nextRadius, 4.,
             "The expansion threshold must remain strictly above three "
             "quarters");
        const double largest = std::numeric_limits<double>::max();
        const auto large = assessSurrogatePathTrust(2., 1., 2., 1., largest,
                                                    largest, true, true);
        check(std::isfinite(large.nextRadius) && large.nextRadius == largest,
              "Capped radius growth must not overflow");

        PotentialPathResult mixed;
        mixed.fullGradient = {
            (V(2) << 3., 4.).finished(), (V(2) << 1., 2.).finished(),
            (V(2) << 1., 2.).finished(), (V(2) << 3., 4.).finished()};
        near(surrogatePathResidualMerit(mixed), 30.,
             "Merit must sum every component of multidimensional residuals");
        rejects([&] { surrogatePathResidualMerit(PotentialPathResult{}); },
                "Empty residuals must be rejected");
        auto invalid = current;
        invalid.fullGradient.pop_back();
        rejects([&] { surrogatePathResidualMerit(invalid); },
                "Odd full-ring residual counts must be rejected");
        invalid = current;
        invalid.fullGradient[0] = V::Zero(0);
        rejects([&] { surrogatePathResidualMerit(invalid); },
                "Empty bead residual dimensions must be rejected");
        invalid = current;
        invalid.fullGradient[0] = V::Zero(2);
        rejects([&] { surrogatePathResidualMerit(invalid); },
                "Inconsistent bead residual dimensions must be rejected");
        invalid = current;
        invalid.fullGradient[0][0] = std::numeric_limits<double>::quiet_NaN();
        rejects([&] { surrogatePathResidualMerit(invalid); },
                "Nonfinite residual components must be rejected");
        invalid = current;
        invalid.fullGradient[0][0] = largest;
        rejects([&] { surrogatePathResidualMerit(invalid); },
                "Overflowing residual merits must be rejected");
        rejects(
            [&] {
                assessSurrogatePathTrust(current, reflected({1.}), current,
                                         trial, 4., 12., false, true);
            },
            "Native and model full-ring node counts must agree");
        rejects(
            [&] {
                assessSurrogatePathTrust(current, mixed, current, trial, 4.,
                                         12., false, true);
            },
            "Native and model residual dimensions must agree");
        rejects(
            [&] {
                assessSurrogatePathTrust(-1., 1., 2., 1., 4., 12., false, true);
            },
            "Negative native merits must be rejected");
        rejects(
            [&] {
                assessSurrogatePathTrust(
                    2., 1., std::numeric_limits<double>::infinity(), 1., 4.,
                    12., false, true);
            },
            "Nonfinite model merits must be rejected");
        rejects(
            [&] {
                assessSurrogatePathTrust(
                    2., 1., 2., std::numeric_limits<double>::quiet_NaN(), 4.,
                    12., false, true);
            },
            "Undefined model merits must be rejected");
        rejects(
            [&] {
                assessSurrogatePathTrust(2., 1., 2., 1., 0., 12., false, true);
            },
            "Nonpositive trust radii must be rejected");
        rejects(
            [&] {
                assessSurrogatePathTrust(2., 1., 2., 1., 4., 3., false, true);
            },
            "Trust radii beyond the caller's maximum must be rejected");
        rejects(
            [&] {
                assessSurrogatePathTrust(
                    2., 1., 2., 1., 4., std::numeric_limits<double>::infinity(),
                    false, true);
            },
            "Nonfinite maximum trust radii must be rejected");

        std::cout << checks
                  << " reflected residual merit, native trust and radius "
                     "checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
