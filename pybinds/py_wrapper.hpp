#ifndef PY_WRAPPER_H
#define PY_WRAPPER_H

// Standard libraries
#include <fstream>
#include <iostream>
#include <string>

// Basics
#include "../../data_types/Vector3_reg.h"

// Bindings
#include <pybind11/pybind11.h>
// Additional
#include <pybind11/eigen.h>
#include <pybind11/operators.h> // For py::self
#include <pybind11/stl.h>

#include <fmt/core.h>
#include <fmt/printf.h>

// Namespaces
using namespace std::string_literals; // For ""s
using namespace pybind11::literals;   // For ""_a
namespace py = pybind11;              // Convention

// Forward declarations
void py_vector3_reg(py::module_ &m);

#endif /* PY_WRAPPER_H */
