// clang-format off
#include "../../py_wrapper.hpp"
#include "../../../gpr/auxiliary/Gradient.h"
// clang-format on

void py_gradient(py::module_ &m) {
    py::class_<aux::Gradient>(m, "Gradient")
        .def(py::init<>())
        .def("calculateDerivativesSameDim",
             &aux::Gradient::calculateDerivativesSameDim,
             py::arg("x1"),
             "x2"_a,
             "conf_info"_a,
             "lengthScale"_a,
             "dims"_a,
             "calc_options"_a,
             "derivatives"_a,
             "derivatives_pt"_a)
        .def("calculateDerivativesDiffDim",
             &aux::Gradient::calculateDerivativesDiffDim,
             py::arg("x1"),
             "x2"_a,
             "conf_info"_a,
             "lengthScale"_a,
             "dims1"_a,
             "dims2"_a,
             "calc_options"_a,
             "direction_x2"_a,
             "derivatives"_a,
             "derivatives_pt"_a)
        .def("__repr__", [](aux::Gradient &self) { return "<GPR Gradient>"s; });
}
