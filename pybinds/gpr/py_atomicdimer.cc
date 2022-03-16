// clang-format off
#include "../py_wrapper.hpp"
#include "../../gpr/AtomicDimer.h"
// clang-format on

void py_atomicdimer(py::module_ &m) {
    py::class_<atmd::AtomicDimer>(m, "AtomicDimer")
        .def(py::init<>())
        .def("initialize", &atmd::AtomicDimer::initialize)
        .def("setAtomsConfiguration", &atmd::AtomicDimer::setAtomsConfiguration)
        // .def("execute", &atmd::AtomicDimer::execute)
        // .def("callGeneralPotentialFromEON", &atmd::AtomicDimer::callGeneralPotentialFromEON)
        .def("isFinalConvergenceReached", &atmd::AtomicDimer::isFinalConvergenceReached)
        .def("isRotationalConvergenceReached", &atmd::AtomicDimer::isRotationalConvergenceReached)
        .def("rotateDimer", &atmd::AtomicDimer::rotateDimer)
        .def("translateDimer", &atmd::AtomicDimer::translateDimer)
        .def_property_readonly("FinalForceAtMidPoint", &atmd::AtomicDimer::getFinalCoordOfMidPoint)
        .def_property_readonly("FinalCoordOfMidPoint", &atmd::AtomicDimer::getFinalCoordOfMidPoint)
        .def_property_readonly("TotalForceCalls", &atmd::AtomicDimer::getTotalForceCalls)
        .def_property_readonly("TotalGPRForceCalls", &atmd::AtomicDimer::getTotalGPRForceCalls)
        .def_property_readonly("Iterations", &atmd::AtomicDimer::getIterations)
        // .def_property_readonly("FinalEnergy", &atmd::AtomicDimer::getFinalEnergy) // TODO: segfaults
        .def_property_readonly("FinalCurvature", &atmd::AtomicDimer::getFinalCurvature)
        .def_property_readonly("FinalOrientation", &atmd::AtomicDimer::getFinalOrientation)
        .def_property_readonly("MidPointCoordForAllObservationPointsRef", &atmd::AtomicDimer::getMidPointCoordForAllObservationPointsRef)
        .def_property_readonly("EnergyForAllObservationPointsRef", &atmd::AtomicDimer::getEnergyForAllObservationPointsRef)
        .def_property_readonly("GradientForAllObservationPointsRef", &atmd::AtomicDimer::getGradientForAllObservationPointsRef)
        .def_property_readonly("GPRModel", &atmd::AtomicDimer::getGPRModel)
        .def("__repr__", [](atmd::AtomicDimer &self) {
            return "<GPR AtomicDimer>"s;
        });
}
