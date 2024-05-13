// clang-format off
#include "../py_wrapper.hpp"
#include "../../gpr/optimization/LBFGS.h"
// clang-format on

void py_lbfgs(py::module_ &m) {
    py::class_<gpr::optim::LBFGS>(m, "LBFGS")
        .def(py::init<>())
        .def("execute", &gpr::optim::LBFGS::execute, py::arg("F"), "info"_a, "z"_a)
        .def("__repr__", [](gpr::optim::LBFGS &self) {
            return "<GPR OPTIM LBFGS>"s;
        });
}
