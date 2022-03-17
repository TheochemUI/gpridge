// clang-format off
#include "../../py_wrapper.hpp"
#include "../../../gpr/covariance_functions/ConstantCF.h"
// clang-format on

void py_constantcf(py::module_ &m) {
    py::class_<gpr::ConstantCF>(m, "ConstantCF")
        .def(py::init<>())
        .def("calculateLogPrior", &gpr::ConstantCF::calculateLogPrior)
        .def("calculateLogPriorGradient", &gpr::ConstantCF::calculateLogPriorGradient)
        .def("calculateCovarianceMatrix", &gpr::ConstantCF::calculateCovarianceMatrix)
        // .def("calculateTrainingCovarianceMatrix", &gpr::ConstantCF::calculateTrainingCovarianceMatrix)
        .def("calculateGradOfCovMatrix", &gpr::ConstantCF::calculateGradOfCovMatrix)
        .def("calculateGradOfCovMatrixWithDerivatives", &gpr::ConstantCF::calculateGradOfCovMatrixWithDerivatives)
        .def("calculateGradOfCovMatrixWithDerivatives2", &gpr::ConstantCF::calculateGradOfCovMatrixWithDerivatives2)
        .def("ginput2", &gpr::ConstantCF::ginput2)
        .def("ginput3", &gpr::ConstantCF::ginput3)
        .def("ginput4", &gpr::ConstantCF::ginput4)
        .def("setConstSigma2", &gpr::ConstantCF::setConstSigma2)
        // .def("setMagnSigma2", &gpr::ConstantCF::setMagnSigma2)
        // .def("setLengthScale", &gpr::ConstantCF::setLengthScale)
        // .def("setConfInfo", &gpr::ConstantCF::setConfInfo)
        .def("setParameters", &gpr::ConstantCF::setParameters)
        // .def("setPriorParametersGaussian", &gpr::ConstantCF::setPriorParametersGaussian)
        // .def("setPriorParametersSqrtt", &gpr::ConstantCF::setPriorParametersSqrtt)
        // .def("getMagnSigma2", &gpr::ConstantCF::getMagnSigma2)
        // .def("getLengthScaleRef", &gpr::ConstantCF::getLengthScaleRef)
        // .def("getPriorParametersGaussian", &gpr::ConstantCF::getPriorParametersGaussian)
        // .def("getPriorParametersSqrtt", &gpr::ConstantCF::getPriorParametersSqrtt)
        // .def("clear", &gpr::ConstantCF::clear)
        .def("combineParameters", &gpr::ConstantCF::combineParameters)
        .def("__repr__", [](gpr::ConstantCF &self) {
            return "<GPR ConstantCF>"s;
        });
}
