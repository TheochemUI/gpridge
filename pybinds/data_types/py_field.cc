// clang-format off
#include "../py_wrapper.hpp"
// clang-format on

// Note that this assumes that the typename elt_type resolves to a double
// TODO: Remove that restriction [WIP::precision]
void py_field(py::module_ &m) {
    py::class_<gpr::Field<double>>(m, "field")
        /*
        ** Constructors
        */
        .def(py::init<>())
        .def(py::init<const gpr::Index_t>())
        .def(py::init<const gpr::Index_t, const gpr::Index_t>())
        .def(py::init<const gpr::Field<double> >())
        // Copy constructors
        .def("__copy__", [](const gpr::Field<double> &self) { return gpr::Field<double>(self); })
        .def(
            "__deepcopy__",
            [](const gpr::Field<double> &self, py::dict) { return gpr::Field<double>(self); },
            "memo"_a)

        /*
        ** Operators
        */
        // TODO: Check that everything is covered
        .def("__call__", // operator()
             [](gpr::Field<double> &self, const gpr::Index_t i, const gpr::Index_t j) { return self(i, j); })
        .def(py::self - py::self)
        .def(py::self + py::self)
        .def(py::self * py::self)
        // .def(py::self / py::self)
        .def(py::self + double())
        .def(py::self - double())
        .def(py::self * double())
        .def(py::self / double())
        .def(py::self += double())
        // .def(py::self -= double())
        .def(py::self *= double())
        .def(py::self /= double())

        /*
        ** Properties
        */
        .def_property_readonly("dimensions", &gpr::Field<double>::getDimensions)
        .def_property_readonly("nrows", &gpr::Field<double>::getNumRows)
        .def_property_readonly("ncols", &gpr::Field<double>::getNumCols)
        // .def_property_readonly(
        //     "data",
        //     py::overload_cast<>(&gpr::Field<double>::getData))
        // .def_property_readonly(
        //     "data",
        //     py::overload_cast<>(&gpr::Field<double>::getData, py::const_))

        /*
        ** Methods
        */
        .def("resize", &gpr::Field<double>::resize, py::arg("rows"), "cols"_a, "flush"_a)
        .def("isEmpty", &gpr::Field<double>::isEmpty)
        .def("getInternalVector", py::overload_cast<>(&gpr::Field<double>::getInternalVector))
        .def("getInternalVector",
             py::overload_cast<>(&gpr::Field<double>::getInternalVector, py::const_))
        .def("setZero", py::overload_cast<>(&gpr::Field<double>::setZero))
        .def("setZero",
             py::overload_cast<const gpr::Index_t /*row*/>(&gpr::Field<double>::setZero),
             py::arg("row"))
        .def("set", &gpr::Field<double>::set, py::arg("value"))
         // TODO: Document / overload set
        .def("setval", [](gpr::Field<double> &self, gpr::Index_t b, gpr::Index_t c, double val){ self(b, c) = val; })
        .def("extractRowAsVector", &gpr::Field<double>::extractRowAsVector, py::arg("i"))
        .def("extractRowAsEigenVector", &gpr::Field<double>::extractRowAsEigenVector, py::arg("i"))
        .def("assignToRow", &gpr::Field<double>::assignToRow, py::arg("i"), "other"_a)
        .def("extractEigenMatrix", &gpr::Field<double>::extractEigenMatrix)
        .def("extractEigenVector", &gpr::Field<double>::extractEigenVector)
        // The transpose is required to prevent awkward transposition in NumPy
            .def("assignFromEigenMatrix", [](gpr::Field<double> &self, Eigen::MatrixXd refmat){if (refmat.cols() == 1) {
                                    self.resize(refmat.cols(), refmat.rows(), true);
                                    self.assignFromEigenMatrix(refmat.transpose());
                            } else if (refmat.cols() > 1){ // Now this is fine
                                    self.resize(refmat.rows(), refmat.cols(), true);
                                    self.assignFromEigenMatrix(refmat);
                            }
            }
                    , py::arg("reference_matrix"))
        .def("dot", &gpr::Field<double>::dot, py::arg("other"))
        .def("norm", &gpr::Field<double>::norm)
        .def("getMean", &gpr::Field<double>::getMean)
        .def("getMaxElt", &gpr::Field<double>::getMaxElt)
        .def("getMinElt", &gpr::Field<double>::getMinElt)
        .def("getMaxAbsElt", &gpr::Field<double>::getMaxAbsElt)
        .def("getMaxAbsEltInRow", &gpr::Field<double>::getMaxAbsEltInRow, py::arg("i"))
        .def("append", py::overload_cast<const gpr::Field<double>& /*other*/>(&gpr::Field<double>::append), py::arg("other"))
        .def("append", py::overload_cast<const gpr::Field<double>& /*other*/, const gpr::Index_t /*i*/>(&gpr::Field<double>::append), py::arg("other"), "i"_a)
        // .def("appendVector", py::overload_cast<const gpr::Field<double>>(&gpr::Field<double>::appendVector), py::arg("other"))
        // .def("appendScalarAsRow", &gpr::Field<double>::appendScalarAsRow, py::arg("value"))
        .def("deleteRow", &gpr::Field<double>::deleteRow, py::arg("i"))
        .def("deleteColumn", &gpr::Field<double>::deleteColumn, py::arg("i"))
        .def("clear", &gpr::Field<double>::clear)
        .def("printSizes", &gpr::Field<double>::printSizes)
        .def("print", &gpr::Field<double>::print)
        // // Redundant, these are read from properties
        // // .def("getDimensions", &gpr::Field::getDimensions)
        // // .def("getNumRows", &gpr::Field::getNumRows)
        // // .def("getNumCols", &gpr::Field::getNumCols)

        /*
        ** Python helpers
        */
        .def("__repr__", [](const gpr::Field<double> &a) { return "<gpr::Field object>"; });
}
