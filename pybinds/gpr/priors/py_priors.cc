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
            std::ostringstream oss;
            oss << "mu: " << self.getMu() << "\t s2: " << self.getS2() << "\t nu: " << self.getNu()
                << "\n <PriorGaussian>";
            return oss.str();
        });
    py::class_<gpr::PriorLogUnif, gpr::PriorBase, PyPriorBase<gpr::PriorLogUnif>>(m,
                                                                                  "PriorLogUnif")
        .def(py::init<>())
        .def("calculateLogPrior", &gpr::PriorLogUnif::calculateLogPrior, py::arg("a"))
        .def("calculateLogPriorGradient",
             &gpr::PriorLogUnif::calculateLogPriorGradient,
             py::arg("x"))
        .def("__repr__", [](const gpr::PriorLogUnif &self) {
            std::ostringstream oss;
            oss << "mu: " << self.getMu() << "\t s2: " << self.getS2() << "\t nu: " << self.getNu()
                << "\n <PriorLogUnif>";
            return oss.str();
        });
    py::class_<gpr::PriorSqrtt, gpr::PriorBase, PyPriorBase<gpr::PriorSqrtt>>(m, "PriorSqrtt")
        .def(py::init<>())
        .def("calculateLogPrior", &gpr::PriorSqrtt::calculateLogPrior, py::arg("a"))
        .def(
            "calculateLogPriorGradient", &gpr::PriorSqrtt::calculateLogPriorGradient, py::arg("x"))
        .def("__repr__", [](const gpr::PriorSqrtt &self) {
            std::ostringstream oss;
            oss << "mu: " << self.getMu() << "\t s2: " << self.getS2() << "\t nu: " << self.getNu()
                << "\n <PriorSqrtt>";
            return oss.str();
        });
    py::class_<gpr::PriorT, gpr::PriorBase, PyPriorBase<gpr::PriorT>>(m, "PriorT")
        .def(py::init<>())
        .def("calculateLogPrior", &gpr::PriorT::calculateLogPrior, py::arg("a"))
        .def("calculateLogPriorGradient", &gpr::PriorT::calculateLogPriorGradient, py::arg("x"))
        .def("__repr__", [](const gpr::PriorT &self) {
            std::ostringstream oss;
            oss << "mu: " << self.getMu() << "\t s2: " << self.getS2() << "\t nu: " << self.getNu()
                << "\n <PriorT>";
            return oss.str();
        });
    py::class_<gpr::PriorUnif, gpr::PriorBase, PyPriorBase<gpr::PriorUnif>>(m, "PriorUnif")
        .def(py::init<>())
        .def("calculateLogPrior", &gpr::PriorUnif::calculateLogPrior, py::arg("a"))
        .def("calculateLogPriorGradient", &gpr::PriorUnif::calculateLogPriorGradient, py::arg("x"))
        .def("__repr__", [](const gpr::PriorUnif &self) {
            std::ostringstream oss;
            oss << "mu: " << self.getMu() << "\t s2: " << self.getS2() << "\t nu: " << self.getNu()
                << "\n <PriorUnif>";
            return oss.str();
        });
}
