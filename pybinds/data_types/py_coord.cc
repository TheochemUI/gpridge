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

        /*
        ** Operators
        */

        /*
        ** Methods
        */
        //  .def("at",
        // [](gpr::Coord &self, const gpr::Index_t i, const gpr::Index_t j)
        // {
        //     self.at(i, j);
        // })
        // .def("at", py::overload_cast<const gpr::Index_t>(&gpr::Coord::at), py::arg("i"))
        // .def("at", py::overload_cast<const gpr::Index_t /*i*/, const gpr::Index_t /*j*/>(&gpr::Coord::at), py::arg("i"), "j"_a)

        /*
        ** Properties
        */
        // TODO: Bind access to and from data and x,y,z

        /*
        ** Python helpers
        */
        .def("__repr__", [](const gpr::Coord &a) {
            return "<Coord object>";
        });
}
