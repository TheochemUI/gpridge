// clang-format off
#include "../py_wrapper.hpp"
#include "../../gpr/optimization/LBFGS.h"
// clang-format on

void py_lbfgs(py::module_ &m) {
    py::class_<gpr::optim::Dimer>(m, "Dimer")
        .def(py::init<double /* separation */>())
        .def("translate", &gpr::optim::gpr::optim::execute, py::arg("R"), "orient"_a, "F"_a, "curv"_a, "param_trans"_a, "transinfo"_a, "R_new"_a)
        .def("__repr__", [](gpr::optim::Dimer &self) {
            return "<GPR OPTIM LBFGS>"s;
        });
}
