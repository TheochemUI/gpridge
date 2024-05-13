// clang-format off
#include "../py_wrapper.hpp"
#include "../../gpr/dimer/Dimer.h"
// clang-format on

void py_dimer(py::module_ &m) {
    py::class_<dimer::Dimer>(m, "Dimer")
        .def(py::init<double /* separation */>())
        .def("translate", &dimer::Dimer::translate, py::arg("R"), "orient"_a, "F"_a, "curv"_a, "param_trans"_a, "transinfo"_a, "R_new"_a)
        .def("rotate", &dimer::Dimer::rotate, py::arg("R"), "orient"_a, "G01"_a, "potential"_a, "T_anglerot"_a, "estim_Curv"_a, "all_obs"_a, "gpr_model"_a, "rotinfo"_a, "orient_new"_a, "Curv"_a, "image1"_a)
        .def("rotateForce", &dimer::Dimer::rotateForce, py::arg("G01"), "orient"_a, "F_rot"_a)
        .def("translateForce", &dimer::Dimer::translateForce, py::arg("F"), "orient"_a, "F_trans"_a)
        .def("estimateRotationalAngle", &dimer::Dimer::estimateRotationalAngle, py::arg("orient"), "G01"_a, "F_rot_oriented"_a)
        .def("__repr__", [](dimer::Dimer &self) {
            return "<GPR Dimer>"s;
        });
}
