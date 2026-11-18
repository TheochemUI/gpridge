// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "rgpot/ExternalPot/external_potentials.h"

#include <Eigen/Core>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gpr/md/DynamicsError.h"
#include "gpr/md/LongStrideMode.h"
#include "gpr/potentials/ActiveGprModelPotential.h"
#include "gpr/potentials/EnginePotential.h"
#include "rgpot/Potential.hpp"

namespace {

// eV -> amu Angstrom^2 / ps^2.
constexpr double kAcceleration = 9648.533212331001;
constexpr std::size_t kMaxReflectionPasses = 8;

void writeError(char* output, std::size_t capacity, const std::string& message)
{
    if (output != nullptr && capacity != 0)
        std::snprintf(output, capacity, "%s", message.c_str());
}

double parseDouble(const std::string& text, const char* field)
{
    std::size_t consumed = 0;
    const double value = std::stod(text, &consumed);
    if (consumed != text.size() || !std::isfinite(value))
        throw std::invalid_argument(std::string(field) + " is not finite");
    return value;
}

std::size_t parseSize(const std::string& text, const char* field)
{
    std::size_t value = 0;
    const auto result =
        std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size())
        throw std::invalid_argument(std::string(field) + " is not an integer");
    return value;
}

std::vector<double> parseDoubles(const std::string& text, const char* field)
{
    std::vector<double> values;
    std::size_t begin = 0;
    while (begin <= text.size()) {
        const std::size_t end = text.find(',', begin);
        values.push_back(parseDouble(
            text.substr(begin, end == std::string::npos ? end : end - begin),
            field));
        if (end == std::string::npos) break;
        begin = end + 1;
    }
    return values;
}

std::vector<int> parseIntegers(const std::string& text, const char* field)
{
    std::vector<int> values;
    std::size_t begin = 0;
    while (begin <= text.size()) {
        const std::size_t end = text.find(',', begin);
        const std::string item =
            text.substr(begin, end == std::string::npos ? end : end - begin);
        int value = 0;
        const auto result =
            std::from_chars(item.data(), item.data() + item.size(), value);
        if (result.ec != std::errc{} ||
            result.ptr != item.data() + item.size())
            throw std::invalid_argument(std::string(field) +
                                        " contains a non-integer");
        values.push_back(value);
        if (end == std::string::npos) break;
        begin = end + 1;
    }
    return values;
}

std::vector<unsigned char> parseHex(const std::string& text)
{
    if (text.size() % 2 != 0)
        throw std::invalid_argument("oracle_config_hex has odd length");
    std::vector<unsigned char> result(text.size() / 2);
    for (std::size_t i = 0; i < result.size(); ++i) {
        unsigned value = 0;
        const char* begin = text.data() + 2 * i;
        const auto conversion = std::from_chars(begin, begin + 2, value, 16);
        if (conversion.ec != std::errc{} || conversion.ptr != begin + 2)
            throw std::invalid_argument("oracle_config_hex is not hexadecimal");
        result[i] = static_cast<unsigned char>(value);
    }
    return result;
}

struct Config {
    enum class Mode { Standard, LongStride };

    std::size_t atoms = 0;
    std::vector<double> masses;
    std::vector<int> atomic_numbers;
    std::array<double, 9> box{};
    std::string model;
    std::string oracle_engine;
    std::vector<unsigned char> oracle_config;
    double energy_threshold = 0.0;
    double force_threshold = 0.0;
    Mode mode = Mode::Standard;
    std::size_t stride_microsteps = 10;
    double flow_variance_threshold = 1.0;
    gpr::md::LongStrideMode::Config flow;
};

Config parseConfig(const void* data, std::size_t size, const char* options)
{
    if (data == nullptr || size == 0)
        throw std::invalid_argument("gpridge MD session specification is empty");
    if (options != nullptr && options[0] != '\0')
        throw std::invalid_argument("gpridge MD session options are reserved");
    std::istringstream input(
        std::string(static_cast<const char*>(data), size));
    std::string line;
    if (!std::getline(input, line) || line != "rgpot-md-session-v1")
        throw std::invalid_argument(
            "specification must start with rgpot-md-session-v1");
    std::unordered_map<std::string, std::string> fields;
    while (std::getline(input, line)) {
        if (line.empty() || line.front() == '#') continue;
        const std::size_t equal = line.find('=');
        if (equal == 0 || equal == std::string::npos)
            throw std::invalid_argument("invalid session specification line");
        if (!fields.emplace(line.substr(0, equal), line.substr(equal + 1))
                 .second)
            throw std::invalid_argument("duplicate session specification key");
    }
    Config config;
    for (const auto& [key, value]: fields) {
        if (key == "mode") {
            if (value == "standard")
                config.mode = Config::Mode::Standard;
            else if (value == "long_stride")
                config.mode = Config::Mode::LongStride;
            else
                throw std::invalid_argument(
                    "mode must be standard or long_stride");
        } else if (key == "n_atoms") {
            config.atoms = parseSize(value, "n_atoms");
        } else if (key == "masses_amu") {
            config.masses = parseDoubles(value, "masses_amu");
        } else if (key == "atomic_numbers") {
            config.atomic_numbers = parseIntegers(value, "atomic_numbers");
        } else if (key == "box_angstrom") {
            const std::vector<double> box =
                parseDoubles(value, "box_angstrom");
            if (box.size() != config.box.size())
                throw std::invalid_argument(
                    "box_angstrom must contain nine values");
            std::copy(box.begin(), box.end(), config.box.begin());
        } else if (key == "model") {
            config.model = value;
        } else if (key == "oracle_engine") {
            config.oracle_engine = value;
        } else if (key == "oracle_config_hex") {
            config.oracle_config = parseHex(value);
        } else if (key == "energy_variance_threshold_ev2") {
            config.energy_threshold =
                parseDouble(value, "energy_variance_threshold_ev2");
        } else if (key == "force_variance_threshold_ev2_per_a2") {
            config.force_threshold =
                parseDouble(value, "force_variance_threshold_ev2_per_a2");
        } else if (key == "stride_microsteps") {
            config.stride_microsteps = parseSize(value, "stride_microsteps");
        } else if (key == "flow_variance_threshold") {
            config.flow_variance_threshold =
                parseDouble(value, "flow_variance_threshold");
        } else if (key == "flow_length_scale") {
            config.flow.gp.length_scale =
                parseDouble(value, "flow_length_scale");
        } else if (key == "flow_signal_variance") {
            config.flow.gp.signal_variance =
                parseDouble(value, "flow_signal_variance");
        } else if (key == "flow_noise_variance") {
            config.flow.gp.noise_variance =
                parseDouble(value, "flow_noise_variance");
        } else if (key == "energy_rescale") {
            if (value == "true")
                config.flow.rescale_energy = true;
            else if (value == "false")
                config.flow.rescale_energy = false;
            else
                throw std::invalid_argument(
                    "energy_rescale must be true or false");
        } else {
            throw std::invalid_argument("unknown session key: " + key);
        }
    }
    if (config.atoms == 0 || config.masses.size() != config.atoms ||
        config.atomic_numbers.size() != config.atoms)
        throw std::invalid_argument(
            "n_atoms, masses_amu, and atomic_numbers disagree");
    if (!fields.contains("box_angstrom"))
        throw std::invalid_argument("box_angstrom is required");
    for (double mass: config.masses)
        if (!(mass > 0.0))
            throw std::invalid_argument("masses must be finite and positive");
    if (config.model.empty() || config.oracle_engine.empty())
        throw std::invalid_argument("model and oracle_engine are required");
    if (!(config.energy_threshold >= 0.0) ||
        !(config.force_threshold >= 0.0))
        throw std::invalid_argument("variance thresholds must be non-negative");
    if (config.mode == Config::Mode::LongStride &&
        (config.stride_microsteps == 0 ||
         !(config.flow_variance_threshold >= 0.0)))
        throw std::invalid_argument(
            "long-stride microsteps and variance threshold are invalid");
    return config;
}

class EngineOracle final : public rgpot::PotentialBase {
public:
    explicit EngineOracle(std::shared_ptr<pot::EnginePotential> engine)
        : rgpot::PotentialBase(rgpot::PotType::UNKNOWN),
          engine_(std::move(engine))
    {
    }

    std::tuple<double, rgpot::types::AtomMatrix, double> operator()(
        const rgpot::types::AtomMatrix& positions,
        const std::vector<int>& atomic_numbers,
        const std::array<std::array<double, 3>, 3>& box) override
    {
        rgpot::types::AtomMatrix forces(positions.rows(), 3);
        double energy = 0.0;
        double variance = 0.0;
        const int status = engine_->force(
            static_cast<long>(positions.rows()), positions.data(),
            atomic_numbers.data(), box.front().data(), forces.data(), &energy,
            &variance);
        if (status != 0)
            throw pot::EngineError(engine_->library(), status,
                                   "MD oracle engine evaluation failed");
        return {energy, std::move(forces), variance};
    }

private:
    std::shared_ptr<pot::EnginePotential> engine_;
};

class SplitMix64 {
public:
    explicit SplitMix64(std::uint64_t seed) : state_(seed) {}

    double normal() noexcept
    {
        if (has_spare_) {
            has_spare_ = false;
            return spare_;
        }
        const double first = uniform();
        const double second = uniform();
        const double radius = std::sqrt(-2.0 * std::log(first));
        constexpr double pi = 3.14159265358979323846;
        const double angle = 2.0 * pi * second;
        spare_ = radius * std::sin(angle);
        has_spare_ = true;
        return radius * std::cos(angle);
    }

private:
    std::uint64_t integer() noexcept
    {
        std::uint64_t value = (state_ += 0x9e3779b97f4a7c15ULL);
        value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
        return value ^ (value >> 31);
    }

    double uniform() noexcept
    {
        const std::uint64_t bits = integer() >> 11;
        return (static_cast<double>(bits) + 0.5) * 0x1.0p-53;
    }

    std::uint64_t state_;
    bool has_spare_ = false;
    double spare_ = 0.0;
};

struct PreparedGeometry {
    std::vector<double> point;
    std::vector<double> normal;
    std::vector<double> inverse_mass_normal;
};

struct PreparedWall {
    std::vector<double> point;
    std::vector<double> normal;
    std::vector<double> tangent_inverse_mass;
    double scale = 0.0;
};

}  // namespace

struct GpridgeMdSession {
    Config config;
    std::shared_ptr<pot::ActiveGprModelPotential> potential;
    std::unique_ptr<gpr::md::LongStrideMode> long_stride;
    std::vector<double> positions;
    std::vector<double> velocities;
    std::vector<double> forces;
    std::vector<double> force_variances;
    double energy = 0.0;
    double energy_variance = 0.0;
    bool dirty = true;

    void storePrediction(const pot::GprModelPotential::Prediction& prediction)
    {
        energy = prediction.energy;
        energy_variance = prediction.energy_variance;
        std::copy(prediction.forces.data(),
                  prediction.forces.data() + prediction.forces.size(),
                  forces.begin());
        std::copy(prediction.force_variances.data(),
                  prediction.force_variances.data() +
                      prediction.force_variances.size(),
                  force_variances.begin());
        dirty = false;
    }

    rgpot::types::AtomMatrix coordinateMatrix() const
    {
        rgpot::types::AtomMatrix coordinates(config.atoms, 3);
        std::copy(positions.begin(), positions.end(), coordinates.data());
        return coordinates;
    }

    std::array<std::array<double, 3>, 3> cell() const
    {
        std::array<std::array<double, 3>, 3> result{};
        std::copy(config.box.begin(), config.box.end(),
                  result.front().data());
        return result;
    }

    void evaluate()
    {
        auto prediction =
            potential->evaluate(coordinateMatrix(), config.atomic_numbers,
                                cell());
        storePrediction(prediction);
    }

    void evaluateOracle()
    {
        auto prediction =
            potential->evaluateOracle(coordinateMatrix(),
                                      config.atomic_numbers, cell());
        storePrediction(prediction);
    }

    void evaluateSurrogate()
    {
        storePrediction(potential->predict(coordinateMatrix()));
    }

    void ensureEvaluated()
    {
        if (dirty) evaluate();
    }

    double kineticEnergy() const
    {
        double twice = 0.0;
        for (std::size_t i = 0; i < velocities.size(); ++i)
            twice += config.masses[i / 3] * velocities[i] * velocities[i] /
                     kAcceleration;
        return 0.5 * twice;
    }

    void kick(double time)
    {
        for (std::size_t i = 0; i < velocities.size(); ++i)
            velocities[i] += time * kAcceleration * forces[i] /
                             config.masses[i / 3];
    }

    void drift(double time)
    {
        for (std::size_t i = 0; i < positions.size(); ++i)
            positions[i] += time * velocities[i];
        dirty = true;
    }

    void oracleStride(double time_step)
    {
        evaluateOracle();
        for (std::size_t microstep = 0;
             microstep < config.stride_microsteps; ++microstep) {
            kick(0.5 * time_step);
            drift(time_step);
            evaluateOracle();
            kick(0.5 * time_step);
        }
    }

    void longStrideStep(double time_step)
    {
        const double stride =
            static_cast<double>(config.stride_microsteps) * time_step;
        const Eigen::Map<const Eigen::VectorXd> initial_positions(
            positions.data(), static_cast<Eigen::Index>(positions.size()));
        const Eigen::Map<const Eigen::VectorXd> initial_velocities(
            velocities.data(), static_cast<Eigen::Index>(velocities.size()));
        const Eigen::VectorXd before_positions = initial_positions;
        const Eigen::VectorXd before_velocities = initial_velocities;
        const double target_energy =
            (dirty ? potential->predict(coordinateMatrix()).energy : energy) +
            kineticEnergy();

        bool accepted = false;
        if (long_stride->fitted()) {
            try {
                Eigen::VectorXd predicted_positions;
                Eigen::VectorXd predicted_velocities;
                double variance = 0.0;
                long_stride->predictFlow(
                    before_positions, before_velocities, stride,
                    predicted_positions, predicted_velocities, variance);
                if (variance <= config.flow_variance_threshold) {
                    rgpot::types::AtomMatrix coordinates(config.atoms, 3);
                    std::copy(predicted_positions.data(),
                              predicted_positions.data() +
                                  predicted_positions.size(),
                              coordinates.data());
                    const auto prediction = potential->predict(coordinates);
                    long_stride->rescaleVelocities(
                        predicted_velocities, target_energy, prediction.energy);
                    positions.assign(predicted_positions.data(),
                                     predicted_positions.data() +
                                         predicted_positions.size());
                    velocities.assign(predicted_velocities.data(),
                                      predicted_velocities.data() +
                                          predicted_velocities.size());
                    storePrediction(prediction);
                    accepted = true;
                }
            } catch (const gpr::md::PosteriorVarianceError&) {
                accepted = false;
            } catch (const gpr::md::FlowConstraintError&) {
                accepted = false;
            }
        }
        if (accepted) return;

        oracleStride(time_step);
        const Eigen::Map<const Eigen::VectorXd> after_positions(
            positions.data(), static_cast<Eigen::Index>(positions.size()));
        const Eigen::Map<const Eigen::VectorXd> after_velocities(
            velocities.data(), static_cast<Eigen::Index>(velocities.size()));
        long_stride->observe(before_positions, before_velocities,
                             after_positions, after_velocities, stride);
        long_stride->fit();
    }

    PreparedGeometry preparePlane(const double* point,
                                  const double* normal) const
    {
        const std::size_t n3 = positions.size();
        PreparedGeometry plane;
        plane.point.assign(point, point + n3);
        plane.normal.assign(normal, normal + n3);
        double norm_squared = 0.0;
        for (double value: plane.normal) norm_squared += value * value;
        const double norm = std::sqrt(norm_squared);
        if (!(norm > 0.0))
            throw std::invalid_argument("plane normal must be nonzero");
        for (double& value: plane.normal) value /= norm;
        double alpha = 0.0;
        for (std::size_t i = 0; i < n3; ++i)
            alpha += plane.normal[i] * plane.normal[i] /
                     config.masses[i / 3];
        if (!(alpha > 0.0))
            throw std::invalid_argument("plane inverse-mass norm is zero");
        plane.inverse_mass_normal.resize(n3);
        for (std::size_t i = 0; i < n3; ++i)
            plane.inverse_mass_normal[i] =
                plane.normal[i] / (alpha * config.masses[i / 3]);
        return plane;
    }

    void projectVelocity(const PreparedGeometry& plane)
    {
        double component = 0.0;
        for (std::size_t i = 0; i < velocities.size(); ++i)
            component += plane.normal[i] * velocities[i];
        for (std::size_t i = 0; i < velocities.size(); ++i)
            velocities[i] -= plane.inverse_mass_normal[i] * component;
    }

    void restorePosition(const PreparedGeometry& plane)
    {
        double component = 0.0;
        for (std::size_t i = 0; i < positions.size(); ++i)
            component +=
                plane.normal[i] * (positions[i] - plane.point[i]);
        for (std::size_t i = 0; i < positions.size(); ++i)
            positions[i] -= plane.inverse_mass_normal[i] * component;
        dirty = true;
    }

    std::vector<PreparedWall> prepareWalls(
        const PreparedGeometry& plane, const double* points,
        const double* normals, std::size_t count) const
    {
        const std::size_t n3 = positions.size();
        std::vector<PreparedWall> walls(count);
        double alpha = 0.0;
        for (std::size_t i = 0; i < n3; ++i)
            alpha += plane.normal[i] * plane.normal[i] /
                     config.masses[i / 3];
        for (std::size_t wall = 0; wall < count; ++wall) {
            auto& prepared = walls[wall];
            prepared.point.assign(points + wall * n3,
                                  points + (wall + 1) * n3);
            prepared.normal.assign(normals + wall * n3,
                                   normals + (wall + 1) * n3);
            double norm_squared = 0.0;
            for (double value: prepared.normal)
                norm_squared += value * value;
            const double norm = std::sqrt(norm_squared);
            if (!(norm > 0.0))
                throw std::invalid_argument("wall normal must be nonzero");
            for (double& value: prepared.normal) value /= norm;
            double mixed = 0.0;
            for (std::size_t i = 0; i < n3; ++i)
                mixed += plane.normal[i] * prepared.normal[i] /
                         config.masses[i / 3];
            const double coefficient = mixed / alpha;
            std::vector<double> tangent(n3);
            double scale_squared = 0.0;
            for (std::size_t i = 0; i < n3; ++i) {
                tangent[i] =
                    prepared.normal[i] - plane.normal[i] * coefficient;
                scale_squared += tangent[i] * tangent[i] /
                                 config.masses[i / 3];
            }
            prepared.scale = std::sqrt(scale_squared);
            prepared.tangent_inverse_mass.resize(n3);
            if (prepared.scale > 0.0)
                for (std::size_t i = 0; i < n3; ++i)
                    prepared.tangent_inverse_mass[i] =
                        tangent[i] /
                        (prepared.scale * config.masses[i / 3]);
        }
        return walls;
    }

    std::uint64_t reflect(const PreparedGeometry& plane,
                          const std::vector<PreparedWall>& walls)
    {
        std::uint64_t hits = 0;
        for (std::size_t pass = 0; pass < kMaxReflectionPasses; ++pass) {
            bool reflected = false;
            for (const auto& wall: walls) {
                if (!(wall.scale > 0.0)) continue;
                double raw = 0.0;
                for (std::size_t i = 0; i < positions.size(); ++i)
                    raw += wall.normal[i] *
                           (positions[i] - wall.point[i]);
                const double excess = raw / wall.scale;
                if (!(excess > 0.0)) continue;
                double velocity_component = 0.0;
                for (std::size_t i = 0; i < velocities.size(); ++i)
                    velocity_component +=
                        wall.tangent_inverse_mass[i] *
                        config.masses[i / 3] * velocities[i];
                for (std::size_t i = 0; i < positions.size(); ++i) {
                    positions[i] -=
                        2.0 * excess * wall.tangent_inverse_mass[i];
                    velocities[i] -=
                        2.0 * velocity_component *
                        wall.tangent_inverse_mass[i];
                }
                restorePosition(plane);
                projectVelocity(plane);
                reflected = true;
                ++hits;
            }
            if (!reflected) return hits;
        }
        for (const auto& wall: walls) {
            if (!(wall.scale > 0.0)) continue;
            double raw = 0.0;
            for (std::size_t i = 0; i < positions.size(); ++i)
                raw += wall.normal[i] * (positions[i] - wall.point[i]);
            if (raw / wall.scale > 0.0)
                throw gpr::md::FlowConstraintError(
                    "wall reflection did not restore the tangent constraint");
        }
        return hits;
    }
};

namespace {

template <typename Function>
int protect(char* error, std::size_t error_size, Function&& function)
{
    try {
        function();
        return 0;
    } catch (const std::exception& exception) {
        writeError(error, error_size, exception.what());
        return 1;
    } catch (...) {
        writeError(error, error_size, "unknown gpridge MD session error");
        return 1;
    }
}

GpridgeMdSession& checked(void* context)
{
    if (context == nullptr)
        throw std::invalid_argument("gpridge MD session is null");
    return *static_cast<GpridgeMdSession*>(context);
}

void checkLength(const GpridgeMdSession& session, std::size_t n3)
{
    if (n3 != session.positions.size())
        throw std::invalid_argument("MD coordinate buffer length mismatch");
}

int setPositions(void* context, const double* positions, std::size_t n3,
                 char* error, std::size_t error_size)
{
    return protect(error, error_size, [&] {
        auto& session = checked(context);
        checkLength(session, n3);
        if (positions == nullptr)
            throw std::invalid_argument("positions are null");
        session.positions.assign(positions, positions + n3);
        session.dirty = true;
    });
}

int setVelocities(void* context, const double* velocities, std::size_t n3,
                  char* error, std::size_t error_size)
{
    return protect(error, error_size, [&] {
        auto& session = checked(context);
        checkLength(session, n3);
        if (velocities == nullptr)
            throw std::invalid_argument("velocities are null");
        session.velocities.assign(velocities, velocities + n3);
    });
}

int stepNve(void* context, double time_step, std::size_t steps, char* error,
            std::size_t error_size)
{
    return protect(error, error_size, [&] {
        auto& session = checked(context);
        if (!(time_step > 0.0) || !std::isfinite(time_step))
            throw std::invalid_argument("NVE time step must be positive");
        if (session.config.mode == Config::Mode::LongStride) {
            for (std::size_t step = 0; step < steps; ++step)
                session.longStrideStep(time_step);
            return;
        }
        session.ensureEvaluated();
        for (std::size_t step = 0; step < steps; ++step) {
            session.kick(0.5 * time_step);
            session.drift(time_step);
            session.evaluate();
            session.kick(0.5 * time_step);
        }
    });
}

int stepLangevin(void* context, double kT, double friction, double time_step,
                 const double* plane_point, const double* plane_normal,
                 const double* wall_points, const double* wall_normals,
                 std::size_t wall_count, std::size_t n3, std::size_t steps,
                 std::uint64_t seed, std::uint64_t* wall_hits, char* error,
                 std::size_t error_size)
{
    return protect(error, error_size, [&] {
        auto& session = checked(context);
        checkLength(session, n3);
        if (session.config.mode == Config::Mode::LongStride)
            throw std::invalid_argument(
                "long_stride mode supports step_nve only");
        if (!(kT > 0.0) || !std::isfinite(kT) || !(friction >= 0.0) ||
            !std::isfinite(friction) || !(time_step > 0.0) ||
            !std::isfinite(time_step) || plane_point == nullptr ||
            plane_normal == nullptr ||
            (wall_count != 0 &&
             (wall_points == nullptr || wall_normals == nullptr)))
            throw std::invalid_argument("invalid Langevin controls");
        const PreparedGeometry plane =
            session.preparePlane(plane_point, plane_normal);
        const std::vector<PreparedWall> walls = session.prepareWalls(
            plane, wall_points, wall_normals, wall_count);
        session.ensureEvaluated();
        session.restorePosition(plane);
        session.projectVelocity(plane);
        const double half_time = 0.5 * time_step;
        const double decay = std::exp(-friction * time_step);
        const double noise =
            std::sqrt(kAcceleration * kT *
                      (1.0 - std::exp(-2.0 * friction * time_step)));
        SplitMix64 generator(seed);
        std::uint64_t hits = 0;
        for (std::size_t step = 0; step < steps; ++step) {
            session.kick(half_time);
            session.projectVelocity(plane);
            session.drift(half_time);
            session.restorePosition(plane);
            hits += session.reflect(plane, walls);
            for (std::size_t i = 0; i < n3; ++i)
                session.velocities[i] =
                    decay * session.velocities[i] +
                    noise /
                        std::sqrt(session.config.masses[i / 3]) *
                        generator.normal();
            session.projectVelocity(plane);
            session.drift(half_time);
            session.restorePosition(plane);
            hits += session.reflect(plane, walls);
            session.evaluate();
            session.kick(half_time);
            session.projectVelocity(plane);
        }
        if (wall_hits != nullptr) *wall_hits = hits;
    });
}

int getState(void* context, double* positions, double* velocities,
             double* forces, std::size_t n3, double* potential_energy,
             double* kinetic_energy, char* error, std::size_t error_size)
{
    return protect(error, error_size, [&] {
        auto& session = checked(context);
        if (positions != nullptr || velocities != nullptr || forces != nullptr)
            checkLength(session, n3);
        session.ensureEvaluated();
        if (positions != nullptr)
            std::copy(session.positions.begin(), session.positions.end(),
                      positions);
        if (velocities != nullptr)
            std::copy(session.velocities.begin(), session.velocities.end(),
                      velocities);
        if (forces != nullptr)
            std::copy(session.forces.begin(), session.forces.end(), forces);
        if (potential_energy != nullptr)
            *potential_energy = session.energy;
        if (kinetic_energy != nullptr)
            *kinetic_energy = session.kineticEnergy();
    });
}

int getMasses(void* context, double* masses, std::size_t atom_count,
              char* error, std::size_t error_size)
{
    return protect(error, error_size, [&] {
        auto& session = checked(context);
        if (masses == nullptr || atom_count != session.config.atoms)
            throw std::invalid_argument("MD mass buffer length mismatch");
        std::copy(session.config.masses.begin(), session.config.masses.end(),
                  masses);
    });
}

int getUncertainty(void* context, double* force_variances, std::size_t n3,
                   double* energy_variance,
                   std::uint64_t* oracle_calls, char* error,
                   std::size_t error_size)
{
    return protect(error, error_size, [&] {
        auto& session = checked(context);
        if (force_variances != nullptr) checkLength(session, n3);
        session.ensureEvaluated();
        if (energy_variance != nullptr)
            *energy_variance = session.energy_variance;
        if (force_variances != nullptr)
            std::copy(session.force_variances.begin(),
                      session.force_variances.end(), force_variances);
        if (oracle_calls != nullptr)
            *oracle_calls = session.potential->oracleCalls();
    });
}

void destroy(void* context)
{
    delete static_cast<GpridgeMdSession*>(context);
}

}  // namespace

#if defined(_WIN32)
#define GPRIDGE_SESSION_EXPORT __declspec(dllexport)
#else
#define GPRIDGE_SESSION_EXPORT __attribute__((visibility("default")))
#endif

extern "C" GPRIDGE_SESSION_EXPORT int rgpot_md_session_engine_create(
    const void* specification, std::size_t specification_size,
    const char* options, rgpot_md_session_ops* operations, void** context,
    std::size_t* atom_count, char* error, std::size_t error_size)
{
    return protect(error, error_size, [&] {
        if (operations == nullptr || context == nullptr ||
            atom_count == nullptr)
            throw std::invalid_argument("MD session output pointer is null");
        Config config =
            parseConfig(specification, specification_size, options);
        std::string loader_error;
        auto unique_engine = pot::EnginePotential::open(
            config.oracle_engine, config.oracle_config, loader_error);
        if (!unique_engine)
            throw std::runtime_error(loader_error);
        std::shared_ptr<pot::EnginePotential> engine(std::move(unique_engine));
        auto oracle = std::make_shared<EngineOracle>(std::move(engine));
        pot::ActiveGprModelPotential::Config active;
        active.energy_variance_threshold = config.energy_threshold;
        active.force_variance_threshold = config.force_threshold;
        auto potential = std::make_shared<pot::ActiveGprModelPotential>(
            config.model, std::move(oracle), active);
        auto session = std::make_unique<GpridgeMdSession>();
        session->positions.assign(3 * config.atoms, 0.0);
        session->velocities.assign(3 * config.atoms, 0.0);
        session->forces.assign(3 * config.atoms, 0.0);
        session->force_variances.assign(3 * config.atoms, 0.0);
        session->config = std::move(config);
        session->potential = std::move(potential);
        if (session->config.mode == Config::Mode::LongStride)
            session->long_stride =
                std::make_unique<gpr::md::LongStrideMode>(
                    session->config.masses, session->config.flow);

        *operations = {};
        operations->struct_size = sizeof(*operations);
        operations->set_positions = setPositions;
        operations->set_velocities = setVelocities;
        operations->step_langevin = stepLangevin;
        operations->step_nve = stepNve;
        operations->get_state = getState;
        operations->get_masses = getMasses;
        operations->destroy = destroy;
        operations->get_uncertainty = getUncertainty;
        *atom_count = session->config.atoms;
        *context = session.release();
    });
}
