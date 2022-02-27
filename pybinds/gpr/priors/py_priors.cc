// clang-format off
#include "../../../gpr/prior/PriorGaussian.h"
#include "../../../gpr/prior/PriorLogUnif.h"
#include "../../../gpr/prior/PriorSqrtt.h"
#include "../../../gpr/prior/PriorT.h"
#include "../../../gpr/prior/PriorUnif.h"
// Binding
#include "py_priorbase.hpp"
// clang-format on

template <class PriorBase = gpr::PriorGaussian>
class PyPriorBase : public PyPriorBaseFactory<PriorBase> {
public:
    using PyPriorBaseFactory<PriorBase>::PyPriorBaseFactory; // Inherit
    // Override pure virtual with non-pure
    double calculateLogPrior(const gpr::Field<double> &x) override {
        PYBIND11_OVERRIDE(double, PriorBase, calculateLogPrior, x);
    };
    gpr::Field<double> calculateLogPriorGradient(const gpr::Field<double> &x) override {
        PYBIND11_OVERRIDE(gpr::Field<double>, PriorBase, calculateLogPriorGradient, x);
    };
};

void py_priors(py::module_ &m) {
    py::class_<gpr::PriorGaussian, gpr::PriorBase, PyPriorBase<>>(m, "PriorGaussian")
        .def(py::init<>())
        .def("calculateLogPrior", &gpr::PriorGaussian::calculateLogPrior, py::arg("a"))
        .def("calculateLogPriorGradient",
             &gpr::PriorGaussian::calculateLogPriorGradient,
             py::arg("x"))
        .def("__repr__", [](const gpr::PriorGaussian &self) {
            return fmt::format(
                "mu: {}\t s2: {}\t nu: {}\n <PriorGaussian>", self.getMu(), self.getS2(), self.getNu());
        });
    py::class_<gpr::PriorLogUnif, gpr::PriorBase, PyPriorBase<gpr::PriorLogUnif>>(m, "PriorLogUnif")
        .def(py::init<>())
        .def("calculateLogPrior", &gpr::PriorLogUnif::calculateLogPrior, py::arg("a"))
        .def("calculateLogPriorGradient",
             &gpr::PriorLogUnif::calculateLogPriorGradient,
             py::arg("x"))
        .def("__repr__", [](const gpr::PriorLogUnif &self) {
            return fmt::format(
                "mu: {}\t s2: {}\t nu: {}\n <PriorLogUnif>", self.getMu(), self.getS2(), self.getNu());
        });
    py::class_<gpr::PriorSqrtt, gpr::PriorBase, PyPriorBase<gpr::PriorSqrtt>>(m, "PriorSqrtt")
        .def(py::init<>())
        .def("calculateLogPrior", &gpr::PriorSqrtt::calculateLogPrior, py::arg("a"))
        .def("calculateLogPriorGradient",
             &gpr::PriorSqrtt::calculateLogPriorGradient,
             py::arg("x"))
        .def("__repr__", [](const gpr::PriorSqrtt &self) {
            return fmt::format(
                "mu: {}\t s2: {}\t nu: {}\n <PriorSqrtt>", self.getMu(), self.getS2(), self.getNu());
        });
    py::class_<gpr::PriorT, gpr::PriorBase, PyPriorBase<gpr::PriorT>>(m, "PriorT")
        .def(py::init<>())
        .def("calculateLogPrior", &gpr::PriorT::calculateLogPrior, py::arg("a"))
        .def("calculateLogPriorGradient",
             &gpr::PriorT::calculateLogPriorGradient,
             py::arg("x"))
        .def("__repr__", [](const gpr::PriorT &self) {
            return fmt::format(
                "mu: {}\t s2: {}\t nu: {}\n <PriorT>", self.getMu(), self.getS2(), self.getNu());
        });
    py::class_<gpr::PriorUnif, gpr::PriorBase, PyPriorBase<gpr::PriorUnif>>(m, "PriorUnif")
        .def(py::init<>())
        .def("calculateLogPrior", &gpr::PriorUnif::calculateLogPrior, py::arg("a"))
        .def("calculateLogPriorGradient",
             &gpr::PriorUnif::calculateLogPriorGradient,
             py::arg("x"))
        .def("__repr__", [](const gpr::PriorUnif &self) {
            return fmt::format(
                "mu: {}\t s2: {}\t nu: {}\n <PriorUnif>", self.getMu(), self.getS2(), self.getNu());
        });
}
