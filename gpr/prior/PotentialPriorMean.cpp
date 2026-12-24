// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "PotentialPriorMean.h"

#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "../potentials/PotentialWrapper.h"
#include "../potentials/RgpotFactory.h"

namespace gpr {
namespace priors {

std::string trim(std::string_view text)
{
    std::size_t begin = 0;
    while (begin < text.size() &&
           std::isspace(static_cast<unsigned char>(text[begin])))
        ++begin;
    std::size_t end = text.size();
    while (end > begin &&
           std::isspace(static_cast<unsigned char>(text[end - 1])))
        --end;
    return std::string(text.substr(begin, end - begin));
}

namespace {

struct ParsedSpec {
    std::string name;
    std::map<std::string, std::string> parameters;
};

// NAME or NAME:key=value,key=value. The first colon separates the name.
ParsedSpec parseSpec(const std::string& spec)
{
    const std::string text = trim(spec);
    if (text.empty())
        throw std::invalid_argument("prior-mean potential spec is empty");
    const auto colon = text.find(':');
    ParsedSpec parsed;
    parsed.name = trim(text.substr(0, colon));
    if (parsed.name.empty())
        throw std::invalid_argument("prior-mean potential name is empty");
    if (colon == std::string::npos) return parsed;
    const std::string body = text.substr(colon + 1);
    if (trim(body).empty())
        throw std::invalid_argument(
            "prior-mean potential parameters are empty");
    std::size_t start = 0;
    while (start <= body.size()) {
        auto stop = body.find(',', start);
        if (stop == std::string::npos) stop = body.size();
        const std::string piece = body.substr(start, stop - start);
        const auto eq = piece.find('=');
        if (eq == std::string::npos)
            throw std::invalid_argument("prior-mean potential parameter '" +
                                        trim(piece) + "' has no value");
        const std::string key = trim(piece.substr(0, eq));
        const std::string value = trim(piece.substr(eq + 1));
        if (key.empty() || value.empty())
            throw std::invalid_argument(
                "prior-mean potential parameter key and value are required");
        if (!parsed.parameters.emplace(key, value).second)
            throw std::invalid_argument("prior-mean potential parameter '" +
                                        key + "' is repeated");
        if (stop == body.size()) break;
        start = stop + 1;
    }
    return parsed;
}

}  // namespace

struct PotentialPriorMean::Impl {
    std::string spec;
    std::string canonical;
    std::map<std::string, std::string> parameters;
    pot::PotentialWrapper potential =
        pot::PotentialWrapper([](long, const double*, const int*, double*,
                                 double*, double*, const double*) {});
    bool owns_potential = false;
    std::vector<int> numbers;
    std::vector<double> fixed;
    std::vector<char> moving;
    std::array<double, 9> cell{};
    long n_atoms = 0;
    Eigen::Index moving_coordinates = 0;
    bool flagged = false;
    bool active = false;
    std::atomic<std::uint64_t> evaluations{0};
    std::atomic<std::uint64_t> nanoseconds{0};

    std::vector<double> assemble(const Eigen::VectorXd& query) const
    {
        if (!flagged) return {query.data(), query.data() + query.size()};
        std::vector<double> coordinates(static_cast<std::size_t>(3 * n_atoms),
                                        0.0);
        std::size_t cursor = 0;
        for (long atom = 0; atom < n_atoms; ++atom) {
            for (int axis = 0; axis < 3; ++axis) {
                const std::size_t slot =
                    static_cast<std::size_t>(3 * atom + axis);
                if (moving[static_cast<std::size_t>(atom)])
                    coordinates[slot] =
                        query(static_cast<Eigen::Index>(cursor++));
                else
                    coordinates[slot] = fixed[slot];
            }
        }
        return coordinates;
    }

    void scatter(const std::vector<double>& forces,
                 PotentialPriorMean::Evaluation& out) const
    {
        if (!flagged) {
            for (Eigen::Index i = 0; i < out.gradient.size(); ++i)
                out.gradient(i) = -forces[static_cast<std::size_t>(i)];
            return;
        }
        std::size_t cursor = 0;
        for (long atom = 0; atom < n_atoms; ++atom) {
            if (!moving[static_cast<std::size_t>(atom)]) continue;
            for (int axis = 0; axis < 3; ++axis) {
                out.gradient(static_cast<Eigen::Index>(cursor++)) =
                    -forces[static_cast<std::size_t>(3 * atom + axis)];
            }
        }
    }
};

PotentialPriorMean::PotentialPriorMean(const AtomsConfiguration& config,
                                       const std::string& spec)
    : impl_(std::make_unique<Impl>())
{
    const ParsedSpec parsed = parseSpec(spec);
    impl_->spec = trim(spec);
    impl_->parameters = parsed.parameters;
    impl_->canonical = pot::canonicalRgpotName(parsed.name);

    pot::RgpotRequest request;
    request.potential = parsed.name;
    request.literals = parsed.parameters;
    auto owned = pot::makeRgpotPotential(request);
    impl_->potential = pot::PotentialWrapper::from_rgpot(
        std::shared_ptr<rgpot::PotentialBase>(std::move(owned)));
    impl_->owns_potential = true;

    const Eigen::Index n = config.atomicNrs.size();
    impl_->n_atoms = static_cast<long>(n);
    impl_->numbers.resize(static_cast<std::size_t>(n));
    for (Eigen::Index i = 0; i < n; ++i)
        impl_->numbers[static_cast<std::size_t>(i)] =
            static_cast<int>(*(config.atomicNrs.data() + i));
    impl_->flagged =
        config.is_frozen.size() == n && config.positions.size() == 3 * n;
    impl_->moving.assign(static_cast<std::size_t>(n), 1);
    if (impl_->flagged) {
        impl_->fixed.assign(static_cast<std::size_t>(3 * n), 0.0);
        for (Eigen::Index i = 0; i < 3 * n; ++i)
            impl_->fixed[static_cast<std::size_t>(i)] =
                *(config.positions.data() + i);
        for (Eigen::Index i = 0; i < n; ++i)
            impl_->moving[static_cast<std::size_t>(i)] =
                *(config.is_frozen.data() + i) == MOVING_ATOM ? 1 : 0;
    }
    Eigen::Index moving_atoms = 0;
    for (char flag: impl_->moving)
        moving_atoms += flag ? 1 : 0;
    impl_->moving_coordinates = 3 * moving_atoms;
    for (int i = 0; i < 9; ++i)
        impl_->cell[static_cast<std::size_t>(i)] = config.cell[i];
    impl_->active = impl_->owns_potential && impl_->moving_coordinates > 0;
}

PotentialPriorMean::~PotentialPriorMean() = default;
PotentialPriorMean::PotentialPriorMean(PotentialPriorMean&&) noexcept = default;
PotentialPriorMean& PotentialPriorMean::operator=(
    PotentialPriorMean&&) noexcept = default;

bool PotentialPriorMean::active() const noexcept
{
    return impl_ && impl_->active;
}

const std::string& PotentialPriorMean::spec() const noexcept
{
    return impl_->spec;
}

const std::string& PotentialPriorMean::canonicalName() const noexcept
{
    return impl_->canonical;
}

const std::map<std::string, std::string>& PotentialPriorMean::parameters()
    const noexcept
{
    return impl_->parameters;
}

std::uint64_t PotentialPriorMean::evaluations() const noexcept
{
    return impl_->evaluations.load(std::memory_order_relaxed);
}

double PotentialPriorMean::seconds() const noexcept
{
    const auto nanos = impl_->nanoseconds.load(std::memory_order_relaxed);
    return static_cast<double>(nanos) * 1e-9;
}

PotentialPriorMean::Evaluation PotentialPriorMean::evaluateLinear(
    const Eigen::VectorXd& positions) const
{
    Evaluation out;
    out.gradient = Eigen::RowVectorXd::Zero(positions.size());
    if (!active() || positions.size() != impl_->moving_coordinates) return out;

    const std::vector<double> coordinates = impl_->assemble(positions);
    std::vector<double> forces(coordinates.size(), 0.0);
    double energy = 0.0;
    {
        const pot::OracleEvaluationScope suppress(0);
        const auto started = std::chrono::steady_clock::now();
        impl_->potential.force(impl_->n_atoms, coordinates.data(),
                               impl_->numbers.data(), forces.data(), &energy,
                               nullptr, impl_->cell.data());
        const auto elapsed = std::chrono::steady_clock::now() - started;
        impl_->nanoseconds.fetch_add(
            static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed)
                    .count()),
            std::memory_order_relaxed);
        impl_->evaluations.fetch_add(1, std::memory_order_relaxed);
    }
    out.energy = energy;
    impl_->scatter(forces, out);
    return out;
}

std::vector<PotentialPriorMean::HessianPair> PotentialPriorMean::hessianLinear(
    const Eigen::VectorXd& positions) const
{
    std::vector<HessianPair> pairs;
    if (!active() || positions.size() != impl_->moving_coordinates ||
        positions.size() % 3 != 0)
        return pairs;
    // Same displacement the physical Hessian already uses
    // (ArcTailSearchOptions::physicalHessianStep).
    constexpr double step = 1e-4;
    const Eigen::Index n = positions.size();
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(n, n);
    for (Eigen::Index column = 0; column < n; ++column) {
        Eigen::VectorXd right = positions;
        Eigen::VectorXd left = positions;
        right(column) += step;
        left(column) -= step;
        const Evaluation upper = evaluateLinear(right);
        const Evaluation lower = evaluateLinear(left);
        for (Eigen::Index row = 0; row < n; ++row)
            hessian(row, column) =
                (upper.gradient(row) - lower.gradient(row)) / (2.0 * step);
    }
    const Eigen::Index atoms = n / 3;
    pairs.reserve(static_cast<std::size_t>(atoms * atoms));
    for (Eigen::Index first = 0; first < atoms; ++first) {
        for (Eigen::Index second = 0; second < atoms; ++second) {
            HessianPair pair;
            pair.first = 3 * first;
            pair.second = 3 * second;
            pair.cartesian = true;
            for (int row = 0; row < 3; ++row)
                for (int column = 0; column < 3; ++column)
                    pair.block(row, column) =
                        hessian(3 * first + row, 3 * second + column);
            pairs.push_back(pair);
        }
    }
    return pairs;
}

void PotentialPriorMean::subtractFromTargets(const Coord& positions,
                                             Eigen::Index energy_count,
                                             Eigen::VectorXd& targets) const
{
    if (!active() || positions.rows() != energy_count ||
        positions.cols() != impl_->moving_coordinates)
        return;
    const Eigen::Index required =
        energy_count + positions.rows() * positions.cols();
    if (targets.size() < required) return;
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        const Evaluation evaluation = evaluate(positions.row(row));
        targets(row) -= evaluation.energy;
        for (Eigen::Index component = 0; component < evaluation.gradient.size();
             ++component) {
            const Eigen::Index target_index =
                energy_count + row + component * positions.rows();
            targets(target_index) -= evaluation.gradient(component);
        }
    }
}

void PotentialPriorMean::addToObservation(Observation& observation) const
{
    if (!active() || observation.R.cols() != impl_->moving_coordinates) return;
    const bool energy_column = observation.E.rows() == observation.R.rows() &&
                               observation.E.cols() >= 1;
    const bool energy_row = observation.E.rows() == 1 &&
                            observation.E.cols() == observation.R.rows();
    const bool gradient = observation.G.rows() == observation.R.rows() &&
                          observation.G.cols() == observation.R.cols();
    if (!gradient || (!energy_column && !energy_row)) return;
    for (Eigen::Index row = 0; row < observation.R.rows(); ++row) {
        const Evaluation evaluation = evaluate(observation.R.row(row));
        if (energy_column)
            observation.E(row, 0) += evaluation.energy;
        else
            observation.E(0, row) += evaluation.energy;
        observation.G.row(row) += evaluation.gradient;
    }
}

bool priorMeanRepeatsOracle(const AtomsConfiguration& config,
                            const std::string& spec,
                            const std::string& oracle_potential,
                            pot::PotentialWrapper& oracle)
{
    if (spec.empty()) return false;
    const auto colon = spec.find(':');
    const std::string name = trim(spec.substr(0, colon));
    if (pot::canonicalRgpotName(name) !=
        pot::canonicalRgpotName(trim(oracle_potential)))
        return false;
    const PotentialPriorMean mean(config, spec);
    if (!mean.active()) return false;
    const Eigen::Index n = config.atomicNrs.size();
    const bool flagged =
        config.is_frozen.size() == n && config.positions.size() == 3 * n;
    Eigen::Index moving_atoms = 0;
    if (!flagged) {
        moving_atoms = n;
    } else {
        for (Eigen::Index atom = 0; atom < n; ++atom)
            if (*(config.is_frozen.data() + atom) == MOVING_ATOM)
                ++moving_atoms;
    }
    Eigen::VectorXd moving(3 * moving_atoms);
    if (!flagged) {
        if (config.positions.size() != moving.size()) return false;
        for (Eigen::Index i = 0; i < moving.size(); ++i)
            moving(i) = *(config.positions.data() + i);
    } else {
        Eigen::Index cursor = 0;
        for (Eigen::Index atom = 0; atom < n; ++atom) {
            if (*(config.is_frozen.data() + atom) != MOVING_ATOM) continue;
            for (int axis = 0; axis < 3; ++axis)
                moving(cursor++) = *(config.positions.data() + 3 * atom + axis);
        }
    }
    return mean.matchesOracle(oracle, moving);
}

bool PotentialPriorMean::matchesOracle(pot::PotentialWrapper& oracle,
                                       const Eigen::VectorXd& geometry) const
{
    if (!active() || geometry.size() != impl_->moving_coordinates) return false;
    const std::vector<double> coordinates = impl_->assemble(geometry);
    std::vector<double> forces(coordinates.size(), 0.0);
    double energy = 0.0;
    {
        const pot::OracleEvaluationScope suppress(0);
        oracle.force(impl_->n_atoms, coordinates.data(), impl_->numbers.data(),
                     forces.data(), &energy, nullptr, impl_->cell.data());
    }
    const Evaluation evaluation = evaluateLinear(geometry);
    if (evaluation.energy != energy) return false;
    if (!impl_->flagged) {
        for (Eigen::Index i = 0; i < evaluation.gradient.size(); ++i)
            if (evaluation.gradient(i) != -forces[static_cast<std::size_t>(i)])
                return false;
        return true;
    }
    std::size_t cursor = 0;
    for (long atom = 0; atom < impl_->n_atoms; ++atom) {
        if (!impl_->moving[static_cast<std::size_t>(atom)]) continue;
        for (int axis = 0; axis < 3; ++axis) {
            if (evaluation.gradient(static_cast<Eigen::Index>(cursor++)) !=
                -forces[static_cast<std::size_t>(3 * atom + axis)])
                return false;
        }
    }
    return true;
}

}  // namespace priors
}  // namespace gpr
