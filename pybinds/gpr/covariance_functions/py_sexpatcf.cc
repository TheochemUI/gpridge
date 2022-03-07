// clang-format off
#include "../../py_wrapper.hpp"
#include "../../../gpr/covariance_functions/SexpatCF.h"
// clang-format on

void py_sexpatcf(py::module_ &m) {
    py::class_<gpr::SexpatCF>(m, "SexpatCF")
        .def(py::init<>())
        .def("calculateLogPrior", &gpr::SexpatCF::calculateLogPrior)
        .def("calculateLogPriorGradient", &gpr::SexpatCF::calculateLogPriorGradient)
        .def("calculateCovarianceMatrix", &gpr::SexpatCF::calculateCovarianceMatrix)
        .def("calculateTrainingCovarianceMatrix", &gpr::SexpatCF::calculateTrainingCovarianceMatrix)
        .def("calculateGradOfCovMatrix", &gpr::SexpatCF::calculateGradOfCovMatrix)
        .def("calculateGradOfCovMatrixWithDerivatives", &gpr::SexpatCF::calculateGradOfCovMatrixWithDerivatives)
        .def("calculateGradOfCovMatrixWithDerivatives2", &gpr::SexpatCF::calculateGradOfCovMatrixWithDerivatives2)
        .def("ginput2", &gpr::SexpatCF::ginput2)
        .def("ginput3", &gpr::SexpatCF::ginput3)
        .def("ginput4", &gpr::SexpatCF::ginput4)
        .def("setMagnSigma2", &gpr::SexpatCF::setMagnSigma2)
        .def("setLengthScale", &gpr::SexpatCF::setLengthScale)
        .def("setConfInfo", &gpr::SexpatCF::setConfInfo)
        .def("setParameters", &gpr::SexpatCF::setParameters)
        .def("setPriorParametersGaussian", &gpr::SexpatCF::setPriorParametersGaussian)
        .def("setPriorParametersSqrtt", &gpr::SexpatCF::setPriorParametersSqrtt)
        .def("getMagnSigma2", &gpr::SexpatCF::getMagnSigma2)
        .def("getLengthScaleRef", &gpr::SexpatCF::getLengthScaleRef)
        .def("getPriorParametersGaussian", &gpr::SexpatCF::getPriorParametersGaussian)
        .def("getPriorParametersSqrtt", &gpr::SexpatCF::getPriorParametersSqrtt)
        .def("clear", &gpr::SexpatCF::clear)
        .def("combineParameters", &gpr::SexpatCF::combineParameters)
        .def("__repr__", [](gpr::SexpatCF &self) {
            return "<GPR SexpatCF>"s;
        });
}
