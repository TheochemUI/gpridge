// clang-format off
#include "../py_wrapper.hpp"
#include "../../gpr/ml/SCG.h"
// clang-format on

// TODO: This cannot be called
void py_scg(py::module_ &m) {
    py::class_<funcmin::SCG>(m, "SCG")
        .def(py::init<>())
        .def("__repr__", [](funcmin::SCG &self) {
            return "<GPR SCG>"s;
        });
}
