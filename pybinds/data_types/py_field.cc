// clang-format off
#include "../py_wrapper.hpp"
#include <cstdint>
// clang-format on

// Note that this assumes that the typename elt_type resolves to a double
// TODO: Remove that restriction [WIP::precision]
void py_field(py::module_ &m) {
    py::class_<gpr::Field<double>>(m, "fieldDouble")
        /*
        ** Constructors
        */
        .def(py::init<>())
        .def(py::init<const gpr::Index_t>())
        .def(py::init<const gpr::Index_t, const gpr::Index_t>())
        .def(py::init<const gpr::Field<double>>())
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
             [](gpr::Field<double> &self, const gpr::Index_t i, const gpr::Index_t j) {
                 return self(i, j);
             })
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
        .def("setval",
             [](gpr::Field<double> &self, gpr::Index_t b, gpr::Index_t c, double val) {
                 self(b, c) = val;
             })
        .def("extractRowAsVector", &gpr::Field<double>::extractRowAsVector, py::arg("i"))
        .def("extractRowAsEigenVector", &gpr::Field<double>::extractRowAsEigenVector, py::arg("i"))
        .def("assignToRow", &gpr::Field<double>::assignToRow, py::arg("i"), "other"_a)
        .def("extractEigenMatrix", &gpr::Field<double>::extractEigenMatrix)
        .def("extractEigenVector", &gpr::Field<double>::extractEigenVector)
        // The transpose is required to prevent awkward transposition in NumPy
        .def(
            "assignFromEigenMatrix",
            [](gpr::Field<double> &self, Eigen::MatrixXd refmat) {
                if (refmat.cols() == 1) {
                    self.resize(refmat.cols(), refmat.rows(), true);
                    self.assignFromEigenMatrix(refmat.transpose());
                } else if (refmat.cols() > 1) { // Now this is fine
                    self.resize(refmat.rows(), refmat.cols(), true);
                    self.assignFromEigenMatrix(refmat);
                }
            },
            py::arg("reference_matrix"))
        .def("dot", &gpr::Field<double>::dot, py::arg("other"))
        .def("norm", &gpr::Field<double>::norm)
        .def("getMean", &gpr::Field<double>::getMean)
        .def("getMaxElt", &gpr::Field<double>::getMaxElt)
        .def("getMinElt", &gpr::Field<double>::getMinElt)
        .def("getMaxAbsElt", &gpr::Field<double>::getMaxAbsElt)
        .def("getMaxAbsEltInRow", &gpr::Field<double>::getMaxAbsEltInRow, py::arg("i"))
        .def("append",
             py::overload_cast<const gpr::Field<double> & /*other*/>(&gpr::Field<double>::append),
             py::arg("other"))
        .def("append",
             py::overload_cast<const gpr::Field<double> & /*other*/, const gpr::Index_t /*i*/>(
                 &gpr::Field<double>::append),
             py::arg("other"),
             "i"_a)
        // .def("appendVector", py::overload_cast<const
        // gpr::Field<double>>(&gpr::Field<double>::appendVector), py::arg("other"))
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
        .def("__repr__", [](const gpr::Field<double> &self) {
            std::ostringstream oss;
            oss << "Values:\n"
                << self.extractEigenMatrix() << "\n"
                << "<gpr::Field<double> object>";
            return oss.str();
        });

    py::class_<gpr::Field<int>>(m, "fieldInt")
        /*
        ** Constructors
        */
        .def(py::init<>())
        .def(py::init<const gpr::Index_t>())
        .def(py::init<const gpr::Index_t, const gpr::Index_t>())
        .def(py::init<const gpr::Field<int>>())
        // Copy constructors
        .def("__copy__", [](const gpr::Field<int> &self) { return gpr::Field<int>(self); })
        .def(
            "__deepcopy__",
            [](const gpr::Field<int> &self, py::dict) { return gpr::Field<int>(self); },
            "memo"_a)

        /*
        ** Operators
        */
        // TODO: Check that everything is covered
        .def("__call__", // operator()
             [](gpr::Field<int> &self, const gpr::Index_t i, const gpr::Index_t j) {
                 return self(i, j);
             })
        .def(py::self - py::self)
        .def(py::self + py::self)
        .def(py::self * py::self)
        // .def(py::self / py::self)
        .def(py::self + int())
        .def(py::self - int())
        .def(py::self * int())
        .def(py::self / int())
        .def(py::self += int())
        // .def(py::self -= int())
        .def(py::self *= int())
        .def(py::self /= int())

        /*
        ** Properties
        */
        .def_property_readonly("dimensions", &gpr::Field<int>::getDimensions)
        .def_property_readonly("nrows", &gpr::Field<int>::getNumRows)
        .def_property_readonly("ncols", &gpr::Field<int>::getNumCols)
        // .def_property_readonly(
        //     "data",
        //     py::overload_cast<>(&gpr::Field<int>::getData))
        // .def_property_readonly(
        //     "data",
        //     py::overload_cast<>(&gpr::Field<int>::getData, py::const_))

        /*
        ** Methods
        */
        .def("resize", &gpr::Field<int>::resize, py::arg("rows"), "cols"_a, "flush"_a)
        .def("isEmpty", &gpr::Field<int>::isEmpty)
        .def("getInternalVector", py::overload_cast<>(&gpr::Field<int>::getInternalVector))
        .def("getInternalVector",
             py::overload_cast<>(&gpr::Field<int>::getInternalVector, py::const_))
        .def("setZero", py::overload_cast<>(&gpr::Field<int>::setZero))
        .def("setZero",
             py::overload_cast<const gpr::Index_t /*row*/>(&gpr::Field<int>::setZero),
             py::arg("row"))
        .def("set", &gpr::Field<int>::set, py::arg("value"))
        // TODO: Document / overload set
        .def("setval",
             [](gpr::Field<int> &self, gpr::Index_t b, gpr::Index_t c, int val) {
                 self(b, c) = val;
             })
        .def("extractRowAsVector", &gpr::Field<int>::extractRowAsVector, py::arg("i"))
        .def("extractRowAsEigenVector", &gpr::Field<int>::extractRowAsEigenVector, py::arg("i"))
        .def("assignToRow", &gpr::Field<int>::assignToRow, py::arg("i"), "other"_a)
        .def("extractEigenMatrix", &gpr::Field<int>::extractEigenMatrix)
        .def("extractEigenVector", &gpr::Field<int>::extractEigenVector)
        // The transpose is required to prevent awkward transposition in NumPy
        .def(
            "assignFromEigenMatrix",
            [](gpr::Field<int> &self, Eigen::MatrixXd refmat) {
                if (refmat.cols() == 1) {
                    self.resize(refmat.cols(), refmat.rows(), true);
                    self.assignFromEigenMatrix(refmat.transpose().cast<int>());
                } else if (refmat.cols() > 1) { // Now this is fine
                    self.resize(refmat.rows(), refmat.cols(), true);
                    self.assignFromEigenMatrix(refmat.cast<int>());
                }
            },
            py::arg("reference_matrix"))
        .def("dot", &gpr::Field<int>::dot, py::arg("other"))
        .def("norm", &gpr::Field<int>::norm)
        .def("getMean", &gpr::Field<int>::getMean)
        .def("getMaxElt", &gpr::Field<int>::getMaxElt)
        .def("getMinElt", &gpr::Field<int>::getMinElt)
        .def("getMaxAbsElt", &gpr::Field<int>::getMaxAbsElt)
        .def("getMaxAbsEltInRow", &gpr::Field<int>::getMaxAbsEltInRow, py::arg("i"))
        .def("append",
             py::overload_cast<const gpr::Field<int> & /*other*/>(&gpr::Field<int>::append),
             py::arg("other"))
        .def("append",
             py::overload_cast<const gpr::Field<int> & /*other*/, const gpr::Index_t /*i*/>(
                 &gpr::Field<int>::append),
             py::arg("other"),
             "i"_a)
        // .def("appendVector", py::overload_cast<const
        // gpr::Field<int>>(&gpr::Field<int>::appendVector), py::arg("other"))
        // .def("appendScalarAsRow", &gpr::Field<int>::appendScalarAsRow, py::arg("value"))
        .def("deleteRow", &gpr::Field<int>::deleteRow, py::arg("i"))
        .def("deleteColumn", &gpr::Field<int>::deleteColumn, py::arg("i"))
        .def("clear", &gpr::Field<int>::clear)
        .def("printSizes", &gpr::Field<int>::printSizes)
        .def("print", &gpr::Field<int>::print)
        // // Redundant, these are read from properties
        // // .def("getDimensions", &gpr::Field::getDimensions)
        // // .def("getNumRows", &gpr::Field::getNumRows)
        // // .def("getNumCols", &gpr::Field::getNumCols)

        /*
        ** Python helpers
        */
        .def("__repr__", [](const gpr::Field<int> &self) {
            std::ostringstream oss;
            oss << "Values:\n"
                << self.extractEigenMatrix() << "\n"
                << "<gpr::Field<int> object>";
            return oss.str();
        });

    py::class_<gpr::Field<gpr::Index_t>>(m, "fieldIndex")
        /*
        ** Constructors
        */
        .def(py::init<>())
        .def(py::init<const gpr::Index_t>())
        .def(py::init<const gpr::Index_t, const gpr::Index_t>())
        .def(py::init<const gpr::Field<gpr::Index_t>>())
        // Copy constructors
        .def("__copy__",
             [](const gpr::Field<gpr::Index_t> &self) { return gpr::Field<gpr::Index_t>(self); })
        .def(
            "__deepcopy__",
            [](const gpr::Field<gpr::Index_t> &self, py::dict) {
                return gpr::Field<gpr::Index_t>(self);
            },
            "memo"_a)

        /*
        ** Operators
        */
        // TODO: Check that everything is covered
        .def("__call__", // operator()
             [](gpr::Field<gpr::Index_t> &self, const gpr::Index_t i, const gpr::Index_t j) {
                 return self(i, j);
             })
        .def(py::self - py::self)
        .def(py::self + py::self)
        .def(py::self * py::self)
        // .def(py::self / py::self)
        .def(py::self + gpr::Index_t())
        .def(py::self - gpr::Index_t())
        .def(py::self * gpr::Index_t())
        .def(py::self / gpr::Index_t())
        .def(py::self += gpr::Index_t())
        // .def(py::self -= gpr::Index_t())
        .def(py::self *= gpr::Index_t())
        .def(py::self /= gpr::Index_t())

        /*
        ** Properties
        */
        .def_property_readonly("dimensions", &gpr::Field<gpr::Index_t>::getDimensions)
        .def_property_readonly("nrows", &gpr::Field<gpr::Index_t>::getNumRows)
        .def_property_readonly("ncols", &gpr::Field<gpr::Index_t>::getNumCols)
        // .def_property_readonly(
        //     "data",
        //     py::overload_cast<>(&gpr::Field<gpr::Index_t>::getData))
        // .def_property_readonly(
        //     "data",
        //     py::overload_cast<>(&gpr::Field<gpr::Index_t>::getData, py::const_))

        /*
        ** Methods
        */
        .def("resize", &gpr::Field<gpr::Index_t>::resize, py::arg("rows"), "cols"_a, "flush"_a)
        .def("isEmpty", &gpr::Field<gpr::Index_t>::isEmpty)
        .def("getInternalVector",
             py::overload_cast<>(&gpr::Field<gpr::Index_t>::getInternalVector))
        .def("getInternalVector",
             py::overload_cast<>(&gpr::Field<gpr::Index_t>::getInternalVector, py::const_))
        .def("setZero", py::overload_cast<>(&gpr::Field<gpr::Index_t>::setZero))
        .def("setZero",
             py::overload_cast<const gpr::Index_t /*row*/>(&gpr::Field<gpr::Index_t>::setZero),
             py::arg("row"))
        .def("set", &gpr::Field<gpr::Index_t>::set, py::arg("value"))
        // TODO: Document / overload set
        .def("setval",
             [](gpr::Field<gpr::Index_t> &self, gpr::Index_t b, gpr::Index_t c, gpr::Index_t val) {
                 self(b, c) = val;
             })
        .def("extractRowAsVector", &gpr::Field<gpr::Index_t>::extractRowAsVector, py::arg("i"))
        .def("extractRowAsEigenVector",
             &gpr::Field<gpr::Index_t>::extractRowAsEigenVector,
             py::arg("i"))
        .def("assignToRow", &gpr::Field<gpr::Index_t>::assignToRow, py::arg("i"), "other"_a)
        .def("extractEigenMatrix", &gpr::Field<gpr::Index_t>::extractEigenMatrix)
        .def("extractEigenVector", &gpr::Field<gpr::Index_t>::extractEigenVector)
        // The transpose is required to prevent awkward transposition in NumPy
        .def(
            "assignFromEigenMatrix",
            [](gpr::Field<gpr::Index_t> &self, Eigen::MatrixXd refmat) {
                if (refmat.cols() == 1) {
                    self.resize(refmat.cols(), refmat.rows(), true);
                    self.assignFromEigenMatrix(refmat.transpose().cast<gpr::Index_t>());
                } else if (refmat.cols() > 1) { // Now this is fine
                    self.resize(refmat.rows(), refmat.cols(), true);
                    self.assignFromEigenMatrix(refmat.cast<gpr::Index_t>());
                }
            },
            py::arg("reference_matrix"))
        .def("dot", &gpr::Field<gpr::Index_t>::dot, py::arg("other"))
        .def("norm", &gpr::Field<gpr::Index_t>::norm)
        .def("getMean", &gpr::Field<gpr::Index_t>::getMean)
        .def("getMaxElt", &gpr::Field<gpr::Index_t>::getMaxElt)
        .def("getMinElt", &gpr::Field<gpr::Index_t>::getMinElt)
        .def("getMaxAbsElt", &gpr::Field<gpr::Index_t>::getMaxAbsElt)
        .def("getMaxAbsEltInRow", &gpr::Field<gpr::Index_t>::getMaxAbsEltInRow, py::arg("i"))
        .def("append",
             py::overload_cast<const gpr::Field<gpr::Index_t> & /*other*/>(
                 &gpr::Field<gpr::Index_t>::append),
             py::arg("other"))
        .def("append",
             py::overload_cast<const gpr::Field<gpr::Index_t> & /*other*/,
                               const gpr::Index_t /*i*/>(&gpr::Field<gpr::Index_t>::append),
             py::arg("other"),
             "i"_a)
        // .def("appendVector", py::overload_cast<const
        // gpr::Field<gpr::Index_t>>(&gpr::Field<gpr::Index_t>::appendVector), py::arg("other"))
        // .def("appendScalarAsRow", &gpr::Field<gpr::Index_t>::appendScalarAsRow,
        // py::arg("value"))
        .def("deleteRow", &gpr::Field<gpr::Index_t>::deleteRow, py::arg("i"))
        .def("deleteColumn", &gpr::Field<gpr::Index_t>::deleteColumn, py::arg("i"))
        .def("clear", &gpr::Field<gpr::Index_t>::clear)
        .def("printSizes", &gpr::Field<gpr::Index_t>::printSizes)
        .def("print", &gpr::Field<gpr::Index_t>::print)
        // // Redundant, these are read from properties
        // // .def("getDimensions", &gpr::Field::getDimensions)
        // // .def("getNumRows", &gpr::Field::getNumRows)
        // // .def("getNumCols", &gpr::Field::getNumCols)

        /*
        ** Python helpers
        */
        .def("__repr__", [](const gpr::Field<gpr::Index_t> &self) {
            std::ostringstream oss;
            oss << "Values:\n"
                << self.extractEigenMatrix() << "\n"
                << "<gpr::Field<gpr::Index_t> object>";
            return oss.str();
        });
}
