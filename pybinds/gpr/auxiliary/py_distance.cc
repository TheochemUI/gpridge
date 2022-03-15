// clang-format off
#include "../../py_wrapper.hpp"
#include "../../../gpr/auxiliary/Distance.h"
// clang-format on

void py_distance(py::module_ &m) {
    py::class_<aux::Distance>(m, "Distance")
        .def(py::init<>())
        .def("dist_max1Dlog", &aux::Distance::dist_max1Dlog, py::arg("x1"),
        "x2"_a, "conf_info"_a, "dist"_a)
        .def("dist_at", &aux::Distance::dist_at, py::arg("x1"),
        "x2"_a, "conf_info"_a, "lengthscale"_a, "dist"_a)
        .def("dist_at_vec", &aux::Distance::dist_at_vec, py::arg("x1"),
        "x2"_a, "conf_info"_a, "lengthscale"_a, "dist"_a)
        .def("mindist_interatomic", &aux::Distance::mindist_interatomic,
        py::arg("x"), "conf_info"_a, "dist"_a)
        .def("__repr__", [](aux::Distance &self) {
            return "<GPR Distance>"s;
        });
}
