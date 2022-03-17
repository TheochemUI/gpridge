// clang-format off
#include "../py_wrapper.hpp"
#include "../../gpr/ml/SCG.h"
#include "../../gpr/ml/GaussianProcessRegression.h"
// clang-format on

void py_scg(py::module_ &m) {
    py::class_<funcmin::SCG>(m, "SCG")
        .def(py::init<>())
        .def(
            "optimize",
            [](funcmin::SCG &self,
               gpr::EigenMatrix x,
               Eigen::VectorXd x_ind,
               Eigen::VectorXd y,
               Eigen::VectorXd w,
               gpr::GaussianProcessRegression &gprmod) {
                self.optimize(x,
                              x_ind,
                              y,
                              w,
                              &gpr::GaussianProcessRegression::evaluateEnergyAndGradient,
                              gprmod);
            },
            py::return_value_policy::reference)
        .def("__repr__", [](funcmin::SCG &self) { return "<GPR SCG>"s; });
}
