// clang-format off
#include "py_wrapper.hpp"
#include "../managers/io/FileManager.h"
// clang-format on

// TODO: Not needed?
void py_managers(py::module_ &m) {
    // These are shorter
    py::class_<gpr::io::FileManager>(m, "FileManager")
        .def(py::init<>());
        // .def("readInputFile", &gpr::io::FileManager::readInputFile, py::arg("file_name"), "parameters"_a)
        // .def("readDataFile", &gpr::io::FileManager::readDataFile<gpr::Coord>, py::arg("file_name"), "data"_a)
        // .def("readDataFile", &gpr::io::FileManager::readDataFile<gpr::Field<double> >, py::arg("file_name"), "data"_a)
        // .def("readFromPlainFile", &gpr::io::FileManager::readFromPlainFile<gpr::InputParameters>, py::arg("file_name"), "field"_a)
        // .def("writePlainFile", &gpr::io::FileManager::writePlainFile<gpr::Field<double> >, py::arg("file_name"), "field"_a, "mode"_a)
        // .def("writeXYZFile", &gpr::io::FileManager::writeXYZFile<gpr::Field<double> >, py::arg("file_name"), "field"_a, "mode"_a)
        // .def("__repr__", [](gpr::io::FileManager &self) {
        //     return fmt::format("<GPR FileManager>");
        // });
}
