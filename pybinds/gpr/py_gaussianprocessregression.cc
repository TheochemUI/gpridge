// clang-format off
#include "../py_wrapper.hpp"
#include "../../gpr/ml/GaussianProcessRegression.h"
// clang-format on

void py_gaussianprocessregression(py::module_ &m) {
    py::class_<gpr::GaussianProcessRegression>(m, "GaussianProcessRegression")
        .def(py::init<>())
        .def("initialize", &gpr::GaussianProcessRegression::initialize,
             py::arg("parameters"), "conf_info"_a)
        .def("setHyperparameters", &gpr::GaussianProcessRegression::setHyperparameters,
             py::arg("all_obs"), "conf_info"_a,
             "update_sexpat_cp_param"_a, "update_const_cf_param"_a,
             "update_sqrt_prior_param"_a)
        // Not actually used
        // .def("setUpDefault", [](gpr::GaussianProcessRegression &self){ self.setUpDefault(); })
        .def("evaluateTrainingCovarianceMatrix", &gpr::GaussianProcessRegression::evaluateTrainingCovarianceMatrix,
             py::arg("x"), "x_ind"_a, "cov_matrix"_a)
        .def("evaluateCovarianceMatrix", &gpr::GaussianProcessRegression::evaluateCovarianceMatrix,
             py::arg("x1"), "x2"_a, "x1_ind"_a, "x2_ind"_a, "C"_a)
        .def("extractUniqueIndices", &gpr::GaussianProcessRegression::extractUniqueIndices,
             py::arg("input_ind"), "output_ind"_a)
        .def("evaluateEnergyAndGradient", &gpr::GaussianProcessRegression::evaluateEnergyAndGradient,
             py::arg("w"), "x"_a, "x_ind"_a, "y"_a, "energy_and_gradient"_a)
        .def("optimize", &gpr::GaussianProcessRegression::optimize,
             py::arg("observation"))
        .def("calculatePotential", &gpr::GaussianProcessRegression::calculatePotential,
             py::arg("image1"))
        .def("setJitterSigma2", &gpr::GaussianProcessRegression::setJitterSigma2,
             py::arg("value"))
        .def("setParameters", [](gpr::GaussianProcessRegression &self,
                                 gpr::GPRSetup &params){ self.setParameters(params); },
             py::arg("parameters"))
        .def("getLikGaussian", &gpr::GaussianProcessRegression::getLikGaussian, py::return_value_policy::reference)
        .def("getSexpAtCovarianceFunction", &gpr::GaussianProcessRegression::getSexpAtCovarianceFunction, py::return_value_policy::reference)
        .def("getConstantCovarianceFunction", &gpr::GaussianProcessRegression::getConstantCovarianceFunction, py::return_value_policy::reference)
        .def("getNumberOfPotentialCalls", &gpr::GaussianProcessRegression::getNumberOfPotentialCalls)
        .def("extractCoordinatesByIndex", &gpr::GaussianProcessRegression::extractCoordinatesByIndex,
             py::arg("x"), "ind_Ddim"_a, "ind"_a, "x_loc"_a)
        .def("assignBlockToMatrix", &gpr::GaussianProcessRegression::assignBlockToMatrix,
             py::arg("ind_Ddim1"), "ind_Ddim2"_a, "row_val"_a, "col_val"_a, "field"_a,
             "matrix"_a, "transpose_field"_a)
        .def("removeColumn", &gpr::GaussianProcessRegression::removeColumn,
             py::arg("column_ind"), "matrix"_a)
        .def("getNumberOfRepetitiveIndices", &gpr::GaussianProcessRegression::getNumberOfRepetitiveIndices,
             py::arg("ind_Ddim"))
        .def("__repr__", [](gpr::GaussianProcessRegression &self) {
            return "<GPR object>"s;
        });
}
