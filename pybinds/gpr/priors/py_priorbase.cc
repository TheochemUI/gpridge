#include "py_priorbase.hpp"

void py_priorbase(py::module_ &m) {
    py::class_<gpr::PriorBase, PyPriorBaseFactory<> >(m, "PriorBase")
        .def(py::init())
        .def_property("mu", &gpr::PriorBase::getMu, &gpr::PriorBase::setMu)
        .def_property("s2", &gpr::PriorBase::getS2, &gpr::PriorBase::setS2)
        .def_property("nu", &gpr::PriorBase::getNu, &gpr::PriorBase::setNu)
        .def("calculateLogPrior", &gpr::PriorBase::calculateLogPrior, py::arg("a"))
        .def("calculateLogPriorGradient", &gpr::PriorBase::calculateLogPriorGradient, py::arg("x"))
        .def("clear", &gpr::PriorBase::clear)
        .def("setParameters", &gpr::PriorBase::setParameters)
        .def("__repr__", [](const gpr::PriorBase &a) { return "<PriorBase object>"; });
}
