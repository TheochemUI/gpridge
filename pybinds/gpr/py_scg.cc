// clang-format off
#include "../py_wrapper.hpp"
#include "../../gpr/ml/SCG.h"
#include "../../gpr/ml/GaussianProcessRegression.h"
// clang-format on

namespace funcmin {
struct fSCG : public SCG {
    fSCG() { SCG::settings.setDefault(); }

    ~fSCG() { SCG::settings.setDefault(); }
    gpr::GaussianProcessRegression gpr_model;
    inline void optimize(const gpr::EigenMatrix &x,
                         const Eigen::VectorXd &x_ind,
                         const Eigen::VectorXd &y,
                         Eigen::VectorXd &w) {
        SCG::optimize(
            x, x_ind, y, w,
            &gpr::GaussianProcessRegression::evaluateEnergyAndGradient,
            gpr_model);
    }
};
} // namespace funcmin

void py_scg(py::module_ &m) {
    py::class_<funcmin::SCG>(m, "tSCG");

    py::class_<funcmin::fSCG, funcmin::SCG>(m, "SCG")
        .def(py::init<>())
        .def_readwrite("gpr_model", &funcmin::fSCG::gpr_model)
        .def("optimize", &funcmin::fSCG::optimize)
        .def("__repr__", [](funcmin::fSCG &self) { return "<GPR SCG>"s; });
}
