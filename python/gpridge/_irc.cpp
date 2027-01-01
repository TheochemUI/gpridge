// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <exception>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gpr/optimization/EndpointConnectivity.h"
#include "structures/Structures.h"

namespace nb = nanobind;

namespace {

using Geometry = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;

nb::dict assessIrc(nb::callable oracle, const std::vector<int> &numbers,
                   const Eigen::VectorXd &masses, const Geometry &saddle,
                   const Geometry &reactant, const Geometry &product,
                   nb::object forward, nb::object reverse, double tolerance,
                   double step, nb::object check_minimum) {
  const Eigen::Index n = masses.size();
  if (n < 2 || static_cast<std::size_t>(n) != numbers.size() ||
      !masses.allFinite() || (masses.array() <= 0).any() || !(tolerance > 0) ||
      !std::isfinite(tolerance) || !(step > 0) || !std::isfinite(step))
    throw std::invalid_argument("invalid IRC masses, atom count or tolerance");
  for (int number : numbers)
    if (gpr::geometry::covalentRadiusOr(number, 0.0) <= 0.0)
      throw std::invalid_argument("missing covalent radius for IRC atom");
  const auto pack = [n](const Geometry &x) -> Eigen::VectorXd {
    if (x.rows() != n || !x.allFinite())
      throw std::invalid_argument("IRC expects one finite xyz row per atom");
    return Eigen::Map<const Eigen::VectorXd>(x.data(), x.size());
  };
  const auto unpack = [n](const Eigen::VectorXd &x) -> Geometry {
    if (x.size() != 3 * n || !x.allFinite())
      throw std::runtime_error("incomplete IRC endpoint");
    return Eigen::Map<const Geometry>(x.data(), n, 3);
  };
  std::exception_ptr error;
  const auto evaluate = [&](const Eigen::VectorXd &x) {
    if (!error) {
      try {
        auto [energy, gradient] =
            nb::cast<std::pair<double, Geometry>>(oracle(unpack(x)));
        if (!std::isfinite(energy))
          throw std::invalid_argument("nonfinite IRC energy");
        return std::make_pair(energy, pack(gradient));
      } catch (...) {
        // No Python or C++ exception may cross the rgsaddle C callback.
        error = std::current_exception();
      }
    }
    return std::pair<double, Eigen::VectorXd>{};
  };
  gpr::optim::TracedIrcEnds ends;
  const auto endpoint = [&](const nb::object &value,
                            auto &measurement) -> Eigen::VectorXd {
    if (!nb::isinstance<gpr::Observation>(value)) {
      Geometry xyz;
      if (!nb::try_cast(value, xyz))
        throw nb::type_error("IRC end must be an xyz array or Observation");
      return pack(xyz);
    }
    const auto &row = nb::cast<const gpr::Observation &>(value);
    if (row.R.rows() != 1 || row.R.cols() != 3 * n ||
        !row.hasSurfaceShape(1, 3 * n) || !row.R.allFinite() ||
        !row.E.allFinite() || !row.G.allFinite())
      throw std::invalid_argument(
          "IRC end requires one finite Observation with 3N coordinates");
    measurement.emplace(gpr::optim::TracedIrcEnds::Measurement{
        row.E(0, 0), row.G.row(0).transpose()});
    return row.R.row(0).transpose();
  };
  ends.forward = endpoint(forward, ends.forward_measurement);
  ends.reverse = endpoint(reverse, ends.reverse_measurement);
  if (!check_minimum.is_none()) {
    if (!PyCallable_Check(check_minimum.ptr()))
      throw nb::type_error("check_minimum must be callable");
    ends.check_minimum = [&](const char *name, const Eigen::VectorXd &x,
                             const Eigen::MatrixXd &columns) {
      // The caller may keep the first stencil while checking a refined end.
      auto result = check_minimum(name, unpack(x), Eigen::MatrixXd(columns));
      if (!PyBool_Check(result.ptr()))
        throw nb::type_error("check_minimum must return a bool");
      return nb::cast<bool>(result);
    };
  }
  gpr::optim::RelaxedEndpointCache deposits;
  const auto report = gpr::optim::assessTracedIrc(
      pack(saddle), masses, tolerance, pack(reactant), pack(product), numbers,
      ends, evaluate, deposits, step);
  if (error)
    std::rethrow_exception(error);
  if (!report.reported || !deposits.ready)
    throw std::runtime_error("could not resolve the deposited IRC endpoints");
  nb::dict result;
  result["connected"] = report.connected;
  result["ambiguous"] = report.ambiguous;
  result["unresolved"] = report.unresolved;
  result["graph_applicable"] = report.graph_applicable;
  result["graph_connected"] = report.graph_connected;
  result["ball_applicable"] = report.ball_applicable;
  result["ball_matched"] = report.ball_matched;
  result["separation_A"] = report.separation;
  const auto bound = [](double radius) -> nb::object {
    return std::isfinite(radius) ? nb::cast(radius) : nb::none();
  };
  result["reactant_ball_A"] = bound(report.reactant_ball);
  result["product_ball_A"] = bound(report.product_ball);
  result["forward_reactant_A"] = report.forward_reactant;
  result["forward_product_A"] = report.forward_product;
  result["reverse_reactant_A"] = report.reverse_reactant;
  result["reverse_product_A"] = report.reverse_product;
  result["reactant_bonds"] = report.reactant_bonds;
  result["product_bonds"] = report.product_bonds;
  result["forward_bonds"] = report.forward_bonds;
  result["reverse_bonds"] = report.reverse_bonds;
  result["reactant"] = unpack(deposits.relaxed_reactant);
  result["product"] = unpack(deposits.relaxed_product);
  result["forward"] = unpack(report.forward_position);
  result["reverse"] = unpack(report.reverse_position);
  result["reactant_eV"] = report.reactant_energy;
  result["product_eV"] = report.product_energy;
  result["forward_eV"] = report.forward_energy;
  result["reverse_eV"] = report.reverse_energy;
  result["oracle_calls"] = report.calls;
  result["deposit_calls"] = report.calls_deposit + report.calls_endpoint_check;
  result["forward_calls"] = report.forward_calls;
  result["reverse_calls"] = report.reverse_calls;
  result["endpoint_stencil_calls"] = report.calls_end_check;
  result["energy_calls"] = report.calls_energy;
  return result;
}
} // namespace

void bindTracedIrc(nb::module_ &m) {
  m.def(
      "assess_traced_irc", &assessIrc, nb::arg("oracle"),
      nb::arg("atomic_numbers"), nb::arg("masses"), nb::arg("saddle"),
      nb::arg("reactant"), nb::arg("product"), nb::arg("forward"),
      nb::arg("reverse"), nb::arg("force_tolerance"),
      nb::arg("hessian_step") = gpr::optim::defaultStencilStep(),
      nb::arg("check_minimum") = nb::none(),
      "Relax and match both ends of a measured IRC to a reactant and product. "
      "Each geometry has one xyz row per atom in angstrom. The callback "
      "returns energy in eV and an (N, 3) gradient in eV/angstrom. "
      "Either end can be a one-row Observation from the same surface. "
      "Only a bitwise coordinate match reuses the energy and gradient. "
      "check_minimum(label, xyz, columns) checks the raw Cartesian Hessian. "
      "A rejection permits one tighter relaxation before assignment. "
      "Validate the saddle index and the path energies independently.");
}
