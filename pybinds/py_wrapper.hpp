#ifndef PY_WRAPPER_H
#define PY_WRAPPER_H

// Standard libraries
#include <fstream>
#include <iostream>
#include <string>
#include <array>

// Basics
// clang-format off
#include "../../data_types/Vector3_reg.h"
#include "../../data_types/Field.h"
#include "../../data_types/Coord.h"

// Bindings
#include <pybind11/pybind11.h>
// Additional
#include <pybind11/eigen.h>
#include <pybind11/operators.h> // For py::self
#include <pybind11/stl.h>
#include <pybind11/functional.h>

#include <fmt/core.h>
#include <fmt/ostream.h> // for eigen
// clang-format on

// Namespaces
using namespace std::string_literals; // For ""s
using namespace pybind11::literals;   // For ""_a
namespace py = pybind11;              // Convention

// Forward declarations
void py_vector3_reg(py::module_ &m);
void py_field(py::module_ &m);
void py_coord(py::module_ &m);
void py_structures(py::module_ &m);
void py_managers(py::module &m);
void py_eampotential(py::module &m);
void py_priorbase(py::module_ &m);
void py_priors(py::module_ &m);
void py_likgaussian(py::module &m);
void py_sexpatcf(py::module &m);
void py_constantcf(py::module &m);
void py_distance(py::module &m);
void py_gradient(py::module &m);
void py_dimer(py::module &m);
void py_lbfgs(py::module &m);
void py_scg(py::module &m);
void py_gaussianprocessregression(py::module &m);
void py_atomicdimer(py::module &m);
void py_problemsetup(py::module &m);

#endif /* PY_WRAPPER_H */
