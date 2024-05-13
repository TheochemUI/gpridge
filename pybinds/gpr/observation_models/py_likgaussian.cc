// clang-format off
#include "../../py_wrapper.hpp"
#include "../../../gpr/observation_models/LikGaussian.h"
// clang-format on

void py_likgaussian(py::module_ &m) {
    // These are shorter
    py::class_<gpr::LikGaussian>(m, "LikGaussian")
        .def(py::init<>())
        .def("evaluateLogPrior", &gpr::LikGaussian::evaluateLogPrior)
        .def("evaluateLogPriorGradient", &gpr::LikGaussian::evaluateLogPriorGradient)
        .def("evaluateTrainingCovarianceMatrix", &gpr::LikGaussian::evaluateTrainingCovarianceMatrix)
        .def("combineParameters", &gpr::LikGaussian::combineParameters)
        .def("setSigma2", &gpr::LikGaussian::setSigma2)
        .def("setPriorParametersGaussian", &gpr::LikGaussian::setPriorParametersGaussian)
        .def("setPriorParametersSqrtt", &gpr::LikGaussian::setPriorParametersSqrtt)
        .def("setParameters", &gpr::LikGaussian::setParameters)
        .def("__repr__", [](gpr::LikGaussian &self) {
            return "<GPR LikGaussian>"s;
        });
}
