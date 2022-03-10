// clang-format off
#include "py_wrapper.hpp"
#include "../structures/Structures.h"
// clang-format on

void py_structures(py::module_ &m) {
    // These are shorter
    py::class_<gpr::Indices2D>(m, "Indices2D")
        .def(py::init<>())
        .def_property("i", [](gpr::Indices2D &self){return self.i; }, [](gpr::Indices2D &self, uint32_t set_i){self.i = set_i; })
        .def_property("j", [](gpr::Indices2D &self){return self.j; }, [](gpr::Indices2D &self, uint32_t set_j){self.j = set_j; })
        .def("__repr__", [](gpr::Indices2D &self) {
            return fmt::format("i: {}\t j: {}\n <GPR Indices2D>", self.i, self.j);
        });
    py::class_<gpr::IterationsLimits>(m, "IterationsLimits")
        .def(py::init<>())
        .def_property("outer", [](gpr::IterationsLimits &self){return self.outer; }, [](gpr::IterationsLimits &self, gpr::Index_t outer_val){self.outer = outer_val; })
        .def_property("inner", [](gpr::IterationsLimits &self){return self.inner; }, [](gpr::IterationsLimits &self, gpr::Index_t inner_val){self.inner = inner_val; })
        .def("setZero", &gpr::IterationsLimits::setZero)
        .def("__repr__", [](gpr::IterationsLimits &self) {
            return fmt::format("outer: {}\t inner: {}\n <GPR IterationsLimits>", self.outer, self.inner);
        });
    py::class_<gpr::GPRSetup>(m, "GPRSetup")
        .def(py::init<>())
        .def_property("sigma2", [](gpr::GPRSetup &self){return self.sigma2; }, [](gpr::GPRSetup &self, double sigma2_val){self.sigma2 = sigma2_val; })
        .def_property("jitter_sigma2", [](gpr::GPRSetup &self){return self.jitter_sigma2; }, [](gpr::GPRSetup &self, double jitter_sigma2_val){self.jitter_sigma2 = jitter_sigma2_val; })
        .def_property("tol_fun", [](gpr::GPRSetup &self){return self.tol_fun; }, [](gpr::GPRSetup &self, double tol_fun_val){self.tol_fun = tol_fun_val; })
        .def_property("tol_X", [](gpr::GPRSetup &self){return self.tol_X; }, [](gpr::GPRSetup &self, double tol_X_val){self.tol_X = tol_X_val; })
        .def_property("optimization_alg", [](gpr::GPRSetup &self){return self.optimization_alg; }, [](gpr::GPRSetup &self, uint8_t optimization_alg_val){self.optimization_alg = optimization_alg_val; })
        .def("clear", &gpr::GPRSetup::clear)
        .def("__repr__", [](gpr::GPRSetup &self) {
            return fmt::format("sigma2: {}\t jitter_sigma2: {}\n <GPR GPRSetup>", self.sigma2, self.jitter_sigma2);
        });
    py::class_<gpr::OptimizationAlgorithmSettings>(m, "OptimizationAlgorithmSettings")
        .def(py::init<>())
        .def_property("check_derivative", [](gpr::OptimizationAlgorithmSettings &self){return self.check_derivative; }, [](gpr::OptimizationAlgorithmSettings &self, bool check_derivative_val){self.check_derivative = check_derivative_val; })
        .def_property("report_level", [](gpr::OptimizationAlgorithmSettings &self){return self.report_level; }, [](gpr::OptimizationAlgorithmSettings &self, uint8_t report_level_val){self.report_level = report_level_val; })
        .def_property("max_iter", [](gpr::OptimizationAlgorithmSettings &self){return self.max_iter; }, [](gpr::OptimizationAlgorithmSettings &self, gpr::Index_t max_iter_val){self.max_iter = max_iter_val; })
        .def_property("tolerance_func", [](gpr::OptimizationAlgorithmSettings &self){return self.tolerance_func; }, [](gpr::OptimizationAlgorithmSettings &self, double tolerance_func_val){self.tolerance_func = tolerance_func_val; })
        .def_property("tolerance_sol", [](gpr::OptimizationAlgorithmSettings &self){return self.tolerance_sol; }, [](gpr::OptimizationAlgorithmSettings &self, double tolerance_sol_val){self.tolerance_sol = tolerance_sol_val; })
        .def_property("lambda_limit", [](gpr::OptimizationAlgorithmSettings &self){return self.lambda_limit; }, [](gpr::OptimizationAlgorithmSettings &self, double lambda_limit_val){self.lambda_limit = lambda_limit_val; })
        .def_property("lambda", [](gpr::OptimizationAlgorithmSettings &self){return self.lambda; }, [](gpr::OptimizationAlgorithmSettings &self, double lambda_val){self.lambda = lambda_val; })
        .def("setDefault", &gpr::OptimizationAlgorithmSettings::setDefault)
        .def("__repr__", [](gpr::OptimizationAlgorithmSettings &self) {
                return fmt::format("check_derivative: {}\t report_level: {}\t max_iter: {}\n tolerance_func: {}\t tolerance_sol: {}\n lambda_limit: {}\t lambda: {}\n <GPR OptimizationAlgorithmSettings>", self.check_derivative, self.report_level, self.max_iter, self.tolerance_func, self.tolerance_sol, self.lambda_limit, self.lambda);
        });
    py::class_<gpr::EnergyAndGradient>(m, "EnergyAndGradient")
        .def(py::init<>())
        .def_property("energy", [](gpr::EnergyAndGradient &self){return self.energy; }, [](gpr::EnergyAndGradient &self, double energy_val){*self.energy = energy_val; })
        .def_property("gradient", [](gpr::EnergyAndGradient &self){return self.gradient; }, [](gpr::EnergyAndGradient &self, Eigen::VectorXd gradient_val){*self.gradient = gradient_val; })
        .def("__repr__", [](gpr::EnergyAndGradient &self) {
            return fmt::format("energy: {}\n <GPR EnergyAndGradient>", *self.energy);
        });
    py::class_<gpr::AtomsPositionAndType>(m, "AtomsPositionAndType")
        .def(py::init<>())
            .def_property("positions", [](gpr::AtomsPositionAndType &self){ return self.positions.extractEigenMatrix(); },
                          [](gpr::AtomsPositionAndType &self, Eigen::MatrixXd pos){
                                  if (pos.cols() == 1){
                                          self.positions.resize(pos.cols(), pos.rows(), true);
                                          self.positions.assignFromEigenMatrix(pos.transpose());
                                  } else if (pos.cols() > 1) {
                                          self.positions.resize(pos.rows(), pos.cols(), true);
                                          self.positions.assignFromEigenMatrix(pos);
                                  }}
            )
            .def_property("type", [](gpr::AtomsPositionAndType &self){return self.type.extractEigenMatrix(); },
                          [](gpr::AtomsPositionAndType &self, Eigen::MatrixXd typedata){
                                  if (typedata.cols() == 1){
                                          self.positions.resize(typedata.cols(), typedata.rows(), true);
                                          self.positions.assignFromEigenMatrix(typedata.transpose());
                                  } else if (typedata.cols() > 1) {
                                          self.positions.resize(typedata.rows(), typedata.cols(), true);
                                          self.positions.assignFromEigenMatrix(typedata);
                                  }}
            )
        .def("__repr__", [](gpr::AtomsPositionAndType &self) {
                return fmt::format("<GPR AtomsPositionAndType>");
        });
}
