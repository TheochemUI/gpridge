// clang-format off
#include "../py_wrapper.hpp"
#include <Eigen/Core>
// clang-format on

// Note that this assumes that the typename elt_type resolves to a double
// TODO: Remove that restriction [WIP::precision]
void py_vector3_reg(py::module_ &m) {
    py::class_<gpr::vector3_reg>(m, "vector3_reg")
        /*
        ** Constructors
        */
        .def(py::init<>())
        .def(py::init<double /*_x*/, double /*_y*/, double /*_z*/>())
        // Copy constructors
        .def("__copy__", [](const gpr::vector3_reg &self) { return gpr::vector3_reg(self); })
        .def(
            "__deepcopy__",
            [](const gpr::vector3_reg &self, py::dict) { return gpr::vector3_reg(self); },
            "memo"_a)

        /*
        ** Operators
        */
        .def(py::self + py::self)
        .def(py::self - py::self)
        .def(py::self * py::self)
        .def(py::self / py::self)
        .def(py::self += py::self)
        .def(py::self -= py::self)
        .def(py::self *= py::self)
        .def(py::self /= py::self)
        .def(py::self + double())
        .def(py::self - double())
        .def(py::self * double())
        .def(py::self / double())
        .def(py::self += double())
        .def(py::self -= double())
        .def(py::self *= double())
        .def(py::self /= double())
        .def("assign",
             [](gpr::vector3_reg &self) {
                 self = gpr::vector3_reg(self);
             }) // vector3_reg &operator=(const vector3_reg &other)
        .def("assign",
             py::overload_cast<double>(
                 &gpr::vector3_reg::operator=)) // vector3_reg &operator=(elt_type value)

        /*
        ** Methods
        */
        .def("set", &gpr::vector3_reg::set, py::kw_only(), py::arg("x"), "y"_a, "z"_a)
        .def("cross", &gpr::vector3_reg::cross, py::arg("other"))
        .def("dot", &gpr::vector3_reg::dot, py::arg("other"))
        .def("length", &gpr::vector3_reg::length)
        .def("rlength", &gpr::vector3_reg::rlength)
        .def("normalize", &gpr::vector3_reg::normalize)
        .def("pack", &gpr::vector3_reg::pack)
        // >> , << and the comma operator are not bound

        /*
        ** Properties
        */
        // Possibly allow data() to be written to as well
        .def_property("data", [](const gpr::vector3_reg &a){ return Eigen::RowVector3d(a.data); },
                      [](gpr::vector3_reg &a, const Eigen::RowVector3d data){
                              a.data[0] = data[0];
                              a.data[1] = data[1];
                              a.data[2] = data[2];
                      })
        .def_property("x", [](const gpr::vector3_reg &a){ return a.x; },
                      [](gpr::vector3_reg &a, const double x){ a.x = x; })
        .def_property("y", [](const gpr::vector3_reg &a){ return a.y; },
                      [](gpr::vector3_reg &a, const double y){ a.y = y; })
        .def_property("z", [](const gpr::vector3_reg &a){ return a.z; },
                      [](gpr::vector3_reg &a, const double z){ a.z = z; })

        /*
        ** Python helpers
        */

        .def("__repr__", [](const gpr::vector3_reg &a) {
            std::ostringstream stream;
            stream << a;
            return stream.str();
        });
    py::implicitly_convertible<std::vector<double>, gpr::vector3_reg>();
}
