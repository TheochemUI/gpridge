// clang-format off
#include "../../py_wrapper.hpp"
#include "../../../gpr/auxiliary/ProblemSetUp.h"
// clang-format on

void py_problemsetup(py::module_ &m) {
    py::class_<aux::ProblemSetUp>(m, "ProblemSetUp")
        .def(py::init<>())
        .def("activateFrozenAtoms",
             &aux::ProblemSetUp::activateFrozenAtoms,
             py::arg("R"),
             "activation_distance"_a,
             "atoms_config"_a)
        .def("cutOffEnergy", &aux::ProblemSetUp::cutOffEnergy, py::arg("E_reference"), "E_R"_a)
        // TBD template <typename Pot>
        // .def("initializeEnergyAndGradient",
        //      &aux::ProblemSetUp::initializeEnergyAndGradient<pot::EAMPotential>,
        //      py::arg("E_reference"),
        //      "atoms_config"_a,
        //      "system_size"_a,
        //      "middle_point"_a,
        //      "general_potential"_a,
        //      "num_of_calls"_a)
        .def("__repr__", [](aux::ProblemSetUp &self) { return "<GPR ProblemSetUp>"s; });
}
