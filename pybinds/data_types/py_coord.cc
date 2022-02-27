// clang-format off
#include "../py_wrapper.hpp"
// clang-format on

// Note that this assumes that the typename elt_type resolves to a double
// TODO: Remove that restriction [WIP::precision]
void py_coord(py::module_ &m) {
    py::class_<gpr::Coord, gpr::Field<double> >(m, "coord")
        /*
        ** Constructors
        */
        .def(py::init<>())
        // Copy constructors
        .def("__copy__", [](const gpr::Coord &self) { return gpr::Coord(self); })
        .def(
            "__deepcopy__",
            [](const gpr::Coord &self, py::dict) { return gpr::Coord(self); },
            "memo"_a)

        /*
        ** Operators
        */

        /*
        ** Properties
        */
        .def_property_readonly("npoints", &gpr::Coord::getNumPoints)

        /*
        ** Methods
        */
        // Since these use a lot of classes defined elsewhere these are easier to bind manually
         .def("at",
        [](gpr::Coord &self, const gpr::Index_t i, const gpr::Index_t j)
        {
            self.at(i, j);
        })
         .def("at",
        [](gpr::Coord &self, const gpr::Index_t i)
        {
            self.at(i);
        })
         .def("set",
        [](gpr::Coord &self, const gpr::Index_t i, const gpr::vector3_reg vec)
        {
            self.set(i, vec);
        })
         .def("set",
        [](gpr::Coord &self, const gpr::Index_t i, const gpr::Index_t j, const gpr::vector3_reg vec)
        {
            self.set(i, j, vec);
        })
        // FIXME: This function does NOT do what one expects
        .def("appendVector3D", &gpr::Coord::appendVector3D, py::arg("vector"))
        .def("deleteColumnAt", &gpr::Coord::deleteColumnAt, py::arg("j"))
        .def("normalizeRow", &gpr::Coord::normalizeRow, py::arg("i"))

        /*
        ** Python helpers
        */
        .def("__repr__", [](const gpr::Coord &a) {
            a.print();
            return "<Coord object>";
        });
}
