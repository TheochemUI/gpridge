// clang-format off
#include "py_wrapper.hpp"
#include "../structures/Structures.h"
// clang-format on

void py_structures(py::module_ &m) {
    py::class_<gpr::Indices2D>(m, "Indices2D")
        .def(py::init<>())
        .def_property(
            "i",
            [](gpr::Indices2D &self) { return self.i; },
            [](gpr::Indices2D &self, uint32_t set_i) { self.i = set_i; })
        .def_property(
            "j",
            [](gpr::Indices2D &self) { return self.j; },
            [](gpr::Indices2D &self, uint32_t set_j) { self.j = set_j; })
        .def("__repr__", [](gpr::Indices2D &self) {
            return fmt::format("i: {}\t j: {}\n <GPR Indices2D>", self.i, self.j);
        });
    py::class_<gpr::IterationsLimits>(m, "IterationsLimits")
        .def(py::init<>())
        .def_property(
            "outer",
            [](gpr::IterationsLimits &self) { return self.outer; },
            [](gpr::IterationsLimits &self, gpr::Index_t outer_val) { self.outer = outer_val; })
        .def_property(
            "inner",
            [](gpr::IterationsLimits &self) { return self.inner; },
            [](gpr::IterationsLimits &self, gpr::Index_t inner_val) { self.inner = inner_val; })
        .def("setZero", &gpr::IterationsLimits::setZero)
        .def("__repr__", [](gpr::IterationsLimits &self) {
            return fmt::format(
                "outer: {}\t inner: {}\n <GPR IterationsLimits>", self.outer, self.inner);
        });
    py::class_<gpr::GPRSetup>(m, "GPRSetup")
        .def(py::init<>())
        .def_property(
            "sigma2",
            [](gpr::GPRSetup &self) { return self.sigma2; },
            [](gpr::GPRSetup &self, double sigma2_val) { self.sigma2 = sigma2_val; })
        .def_property(
            "jitter_sigma2",
            [](gpr::GPRSetup &self) { return self.jitter_sigma2; },
            [](gpr::GPRSetup &self, double jitter_sigma2_val) {
                self.jitter_sigma2 = jitter_sigma2_val;
            })
        .def_property(
            "tol_fun",
            [](gpr::GPRSetup &self) { return self.tol_fun; },
            [](gpr::GPRSetup &self, double tol_fun_val) { self.tol_fun = tol_fun_val; })
        .def_property(
            "tol_X",
            [](gpr::GPRSetup &self) { return self.tol_X; },
            [](gpr::GPRSetup &self, double tol_X_val) { self.tol_X = tol_X_val; })
        .def_property(
            "optimization_alg",
            [](gpr::GPRSetup &self) { return self.optimization_alg; },
            [](gpr::GPRSetup &self, uint8_t optimization_alg_val) {
                self.optimization_alg = optimization_alg_val;
            })
        .def("clear", &gpr::GPRSetup::clear)
        .def("__repr__", [](gpr::GPRSetup &self) {
            return fmt::format("sigma2: {}\t jitter_sigma2: {}\n <GPR GPRSetup>",
                               self.sigma2,
                               self.jitter_sigma2);
        });

    py::class_<gpr::OptimizationAlgorithmSettings>(m, "OptimizationAlgorithmSettings")
        .def(py::init<>())
        .def_property(
            "check_derivative",
            [](gpr::OptimizationAlgorithmSettings &self) { return self.check_derivative; },
            [](gpr::OptimizationAlgorithmSettings &self, bool check_derivative_val) {
                self.check_derivative = check_derivative_val;
            })
        .def_property(
            "report_level",
            [](gpr::OptimizationAlgorithmSettings &self) { return self.report_level; },
            [](gpr::OptimizationAlgorithmSettings &self, uint8_t report_level_val) {
                self.report_level = report_level_val;
            })
        .def_property(
            "max_iter",
            [](gpr::OptimizationAlgorithmSettings &self) { return self.max_iter; },
            [](gpr::OptimizationAlgorithmSettings &self, gpr::Index_t max_iter_val) {
                self.max_iter = max_iter_val;
            })
        .def_property(
            "tolerance_func",
            [](gpr::OptimizationAlgorithmSettings &self) { return self.tolerance_func; },
            [](gpr::OptimizationAlgorithmSettings &self, double tolerance_func_val) {
                self.tolerance_func = tolerance_func_val;
            })
        .def_property(
            "tolerance_sol",
            [](gpr::OptimizationAlgorithmSettings &self) { return self.tolerance_sol; },
            [](gpr::OptimizationAlgorithmSettings &self, double tolerance_sol_val) {
                self.tolerance_sol = tolerance_sol_val;
            })
        .def_property(
            "lambda_limit",
            [](gpr::OptimizationAlgorithmSettings &self) { return self.lambda_limit; },
            [](gpr::OptimizationAlgorithmSettings &self, double lambda_limit_val) {
                self.lambda_limit = lambda_limit_val;
            })
        .def_property(
            "lambda",
            [](gpr::OptimizationAlgorithmSettings &self) { return self.lambda; },
            [](gpr::OptimizationAlgorithmSettings &self, double lambda_val) {
                self.lambda = lambda_val;
            })
        .def("setDefault", &gpr::OptimizationAlgorithmSettings::setDefault)
        .def("__repr__", [](gpr::OptimizationAlgorithmSettings &self) {
            return fmt::format("check_derivative: {}\t report_level: {}\t max_iter: {}\n "
                               "tolerance_func: {}\t tolerance_sol: {}\n lambda_limit: {}\t "
                               "lambda: {}\n <GPR OptimizationAlgorithmSettings>",
                               self.check_derivative,
                               self.report_level,
                               self.max_iter,
                               self.tolerance_func,
                               self.tolerance_sol,
                               self.lambda_limit,
                               self.lambda);
        });

    py::class_<gpr::EnergyAndGradient>(m, "EnergyAndGradient")
        .def(py::init<>())
        .def_property(
            "energy",
            [](gpr::EnergyAndGradient &self) { return self.energy; },
            [](gpr::EnergyAndGradient &self, double energy_val) { *self.energy = energy_val; })
        .def_property(
            "gradient",
            [](gpr::EnergyAndGradient &self) { return self.gradient; },
            [](gpr::EnergyAndGradient &self, Eigen::VectorXd gradient_val) {
                *self.gradient = gradient_val;
            })
        .def("__repr__", [](gpr::EnergyAndGradient &self) {
            return fmt::format("energy: {}\n <GPR EnergyAndGradient>", *self.energy);
        });

    py::class_<gpr::InputParameters>(m, "InputParameters")
        .def(py::init<>())
        .def_property(
            "i_dist",
            [](gpr::InputParameters &self) { return self.i_dist.value; },
            [](gpr::InputParameters &self, int val) { self.i_dist.value = val; })
        .def_property(
            "i_run",
            [](gpr::InputParameters &self) { return self.i_run.value; },
            [](gpr::InputParameters &self, int val) { self.i_run.value = val; })
        .def_property(
            "dist_sp",
            [](gpr::InputParameters &self) {
                std::array<double, 4> a;
                for (int i = 0; i < 4; i++) {
                    a[i] = self.dist_sp.value[i];
                }
                return a;
            },
            [](gpr::InputParameters &self, Eigen::Vector4d val) {
                for (int i = 0; i < 4; i++) {
                    self.dist_sp.value[i] = val[i];
                }
            })
        .def_property(
            "actdist_fro",
            [](gpr::InputParameters &self) { return self.actdist_fro.value; },
            [](gpr::InputParameters &self, int val) { self.actdist_fro.value = val; })
        .def_property(
            "R_all_init", // This is not actually used
            [](gpr::InputParameters &self) { return self.R_all_init.value; },
            [](gpr::InputParameters &self, Eigen::MatrixXd tmpinEig) {
                self.R_all_init.value = tmpinEig.data();
            })
        .def_property(
            "E_all_init", // This is not actually used
            [](gpr::InputParameters &self) { return self.E_all_init.value; },
            [](gpr::InputParameters &self, Eigen::MatrixXd tmpinEig) {
                self.E_all_init.value = tmpinEig.data();
            })
        .def_property(
            "G_all_init", // This is not actually used
            [](gpr::InputParameters &self) { return self.G_all_init.value; },
            [](gpr::InputParameters &self, Eigen::MatrixXd tmpinEig) {
                self.G_all_init.value = tmpinEig.data();
            })
        .def_property(
            "R_init",
            [](gpr::InputParameters &self) {
                std::array<double, 3> a;
                for (int i = 0; i < 3; i++) {
                    a[i] = self.R_init.value[i];
                }
                return a;
            },
            [](gpr::InputParameters &self, Eigen::Vector3d val) {
                for (int i = 0; i < 3; i++) {
                    self.R_init.value[i] = val[i];
                }
            })
        .def_property(
            "E_init",
            [](gpr::InputParameters &self) { return self.E_init.value; },
            [](gpr::InputParameters &self, double val) { self.E_init.value = val; })
        .def_property(
            "G_init",
            [](gpr::InputParameters &self) {
                std::array<double, 3> a;
                for (int i = 0; i < 3; i++) {
                    a[i] = self.G_init.value[i];
                }
                return a;
            },
            [](gpr::InputParameters &self, Eigen::Vector3d val) {
                for (int i = 0; i < 3; i++) {
                    self.G_init.value[i] = val[i];
                }
            })
        .def_property(
            "orient_init",
            [](gpr::InputParameters &self) {
                std::array<double, 3> a;
                for (int i = 0; i < 3; i++) {
                    a[i] = self.orient_init.value[i];
                }
                return a;
            },
            [](gpr::InputParameters &self, Eigen::Vector3d val) {
                for (int i = 0; i < 3; i++) {
                    self.orient_init.value[i] = val[i];
                }
            })
        .def_property(
            "dimer_sep",
            [](gpr::InputParameters &self) { return self.dimer_sep.value; },
            [](gpr::InputParameters &self, double val) { self.dimer_sep.value = val; })
        .def_property(
            "method_rot",
            [](gpr::InputParameters &self) { return self.method_rot.value; },
            [](gpr::InputParameters &self, std::string val) { self.method_rot.value = val; })
        .def_property(
            "method_trans",
            [](gpr::InputParameters &self) { return self.method_trans.value; },
            [](gpr::InputParameters &self, std::string val) { self.method_trans.value = val; })
        .def_property(
            "param_trans",
            [](gpr::InputParameters &self) {
                std::array<double, 2> a;
                for (int i = 0; i < 2; i++) {
                    a[i] = self.param_trans.value[i];
                }
                return a;
            },
            [](gpr::InputParameters &self, Eigen::Vector2d val) {
                for (int i = 0; i < 2; i++) {
                    self.param_trans.value[i] = val[i];
                }
            })
        .def_property(
            "eval_image1",
            [](gpr::InputParameters &self) { return self.eval_image1.value; },
            [](gpr::InputParameters &self, int val) { self.eval_image1.value = val; })
        .def_property(
            "T_dimer",
            [](gpr::InputParameters &self) { return self.T_dimer.value; },
            [](gpr::InputParameters &self, double val) { self.T_dimer.value = val; })
        .def_property(
            "initrot_nogp",
            [](gpr::InputParameters &self) { return self.initrot_nogp.value; },
            [](gpr::InputParameters &self, int val) { self.initrot_nogp.value = val; })
        .def_property(
            "T_anglerot_init",
            [](gpr::InputParameters &self) { return self.T_anglerot_init.value; },
            [](gpr::InputParameters &self, double val) { self.T_anglerot_init.value = val; })
        .def_property(
            "num_iter_initrot",
            [](gpr::InputParameters &self) { return self.num_iter_initrot.value; },
            [](gpr::InputParameters &self, int val) { self.num_iter_initrot.value = val; })
        .def_property(
            "inittrans_nogp",
            [](gpr::InputParameters &self) { return self.inittrans_nogp.value; },
            [](gpr::InputParameters &self, int val) { self.inittrans_nogp.value = val; })
        .def_property(
            "T_anglerot_gp",
            [](gpr::InputParameters &self) { return self.T_anglerot_gp.value; },
            [](gpr::InputParameters &self, double val) { self.T_anglerot_gp.value = val; })
        .def_property(
            "num_iter_rot_gp",
            [](gpr::InputParameters &self) { return self.num_iter_rot_gp.value; },
            [](gpr::InputParameters &self, int val) { self.num_iter_rot_gp.value = val; })
        .def_property(
            "divisor_T_dimer_gp",
            [](gpr::InputParameters &self) { return self.divisor_T_dimer_gp.value; },
            [](gpr::InputParameters &self, int val) { self.divisor_T_dimer_gp.value = val; })
        .def_property(
            "disp_max",
            [](gpr::InputParameters &self) { return self.disp_max.value; },
            [](gpr::InputParameters &self, double val) { self.disp_max.value = val; })
        .def_property(
            "ratio_at_limit",
            [](gpr::InputParameters &self) { return self.ratio_at_limit.value; },
            [](gpr::InputParameters &self, double val) { self.ratio_at_limit.value = val; })
        .def_property(
            "num_bigiter_initloc",
            [](gpr::InputParameters &self) { return self.num_bigiter_initloc.value; },
            [](gpr::InputParameters &self, int val) { self.num_bigiter_initloc.value = val; })
        .def_property(
            "num_bigiter_initparam",
            [](gpr::InputParameters &self) { return self.num_bigiter_initparam.value; },
            [](gpr::InputParameters &self, int val) { self.num_bigiter_initparam.value = val; })
        .def_property(
            "num_bigiter",
            [](gpr::InputParameters &self) { return self.num_bigiter.value; },
            [](gpr::InputParameters &self, int val) { self.num_bigiter.value = val; })
        .def_property(
            "num_iter",
            [](gpr::InputParameters &self) { return self.num_iter.value; },
            [](gpr::InputParameters &self, int val) { self.num_iter.value = val; })
        .def_property(
            "islarge_num_iter",
            [](gpr::InputParameters &self) { return self.islarge_num_iter.value; },
            [](gpr::InputParameters &self, int val) { self.islarge_num_iter.value = val; })
        .def_property(
            "load_file",
            [](gpr::InputParameters &self) { return self.load_file.value; },
            [](gpr::InputParameters &self, std::string val) { self.load_file.value = val; })
        .def_property(
            "save_file",
            [](gpr::InputParameters &self) { return self.save_file.value; },
            [](gpr::InputParameters &self, std::string val) { self.save_file.value = val; })
        .def_property(
            "use_prune",
            [](gpr::InputParameters &self) { return self.use_prune.value; },
            [](gpr::InputParameters &self, bool val) { self.use_prune.value = val; })
        .def_property(
            "start_prune_at",
            [](gpr::InputParameters &self) { return self.start_prune_at.value; },
            [](gpr::InputParameters &self, int val) { self.start_prune_at.value = val; })
        .def_property(
            "nprune_vals",
            [](gpr::InputParameters &self) { return self.nprune_vals.value; },
            [](gpr::InputParameters &self, int val) { self.nprune_vals.value = val; })
        .def_property(
            "prune_threshold",
            [](gpr::InputParameters &self) { return self.prune_threshold.value; },
            [](gpr::InputParameters &self, double val) { self.prune_threshold.value = val; })
        .def_property(
            "debug_output_dir",
            [](gpr::InputParameters &self) { return self.debug_output_dir.value; },
            [](gpr::InputParameters &self, std::string val) { self.debug_output_dir.value = val; })
        .def_property(
            "debug_output_file_R",
            [](gpr::InputParameters &self) { return self.debug_output_file_R.value; },
            [](gpr::InputParameters &self, std::string val) {
                self.debug_output_file_R.value = val;
            })
        .def_property(
            "debug_output_file_E",
            [](gpr::InputParameters &self) { return self.debug_output_file_E.value; },
            [](gpr::InputParameters &self, std::string val) {
                self.debug_output_file_E.value = val;
            })
        .def_property(
            "debug_output_file_G",
            [](gpr::InputParameters &self) { return self.debug_output_file_G.value; },
            [](gpr::InputParameters &self, std::string val) {
                self.debug_output_file_G.value = val;
            })
        .def_property(
            "debug_output_file_extension",
            [](gpr::InputParameters &self) { return self.debug_output_file_extension.value; },
            [](gpr::InputParameters &self, std::string val) {
                self.debug_output_file_extension.value = val;
            })
        .def_property(
            "debug_offset_from_mid_point",
            [](gpr::InputParameters &self) { return self.debug_offset_from_mid_point.value; },
            [](gpr::InputParameters &self, double val) {
                self.debug_offset_from_mid_point.value = val;
            })
        .def_property(
            "debug_dy",
            [](gpr::InputParameters &self) { return self.debug_dy.value; },
            [](gpr::InputParameters &self, double val) { self.debug_dy.value = val; })
        .def_property(
            "debug_dz",
            [](gpr::InputParameters &self) { return self.debug_dz.value; },
            [](gpr::InputParameters &self, double val) { self.debug_dz.value = val; })
        .def_property(
            "debug_level",
            [](gpr::InputParameters &self) { return self.debug_level.value; },
            [](gpr::InputParameters &self, double val) { self.debug_level.value = val; })
        .def_property(
            "pot_general",
            [](gpr::InputParameters &self) { return self.pot_general.value; },
            [](gpr::InputParameters &self, std::string val) { self.pot_general.value = val; })
        // TODO: conf_info, conf_info_inactive
        .def_property(
            "cell_dimensions",
            [](gpr::InputParameters &self) {
                std::array<double, 9> a;
                for (int i = 0; i < 9; i++) {
                    a[i] = self.cell_dimensions.value[i];
                }
                return a;
            },
            [](gpr::InputParameters &self, Eigen::VectorXd val) {
                for (int i = 0; i < 9; i++) {
                    self.cell_dimensions.value[i] = val[i];
                }
            })
        .def_property(
            "gp_sigma2",
            [](gpr::InputParameters &self) { return self.gp_sigma2.value; },
            [](gpr::InputParameters &self, double val) { self.gp_sigma2.value = val; })
        .def_property(
            "jitter_sigma2",
            [](gpr::InputParameters &self) { return self.jitter_sigma2.value; },
            [](gpr::InputParameters &self, double val) { self.jitter_sigma2.value = val; })
        .def_property(
            "optimization_alg",
            [](gpr::InputParameters &self) { return self.optimization_alg.value; },
            [](gpr::InputParameters &self, std::string val) { self.optimization_alg.value = val; })
        .def_property(
            "sigma2",
            [](gpr::InputParameters &self) { return self.sigma2.value; },
            [](gpr::InputParameters &self, double val) { self.sigma2.value = val; })
        .def_property(
            "magnSigma2",
            [](gpr::InputParameters &self) { return self.magnSigma2.value; },
            [](gpr::InputParameters &self, double val) { self.magnSigma2.value = val; })
        .def_property(
            "constSigma2",
            [](gpr::InputParameters &self) { return self.constSigma2.value; },
            [](gpr::InputParameters &self, double val) { self.constSigma2.value = val; })
        .def_property(
            "prior_mu",
            [](gpr::InputParameters &self) { return self.prior_mu.value; },
            [](gpr::InputParameters &self, double val) { self.prior_mu.value = val; })
        .def_property(
            "prior_nu",
            [](gpr::InputParameters &self) { return self.prior_nu.value; },
            [](gpr::InputParameters &self, double val) { self.prior_nu.value = val; })
        .def_property(
            "prior_s2",
            [](gpr::InputParameters &self) { return self.prior_s2.value; },
            [](gpr::InputParameters &self, double val) { self.prior_s2.value = val; })
        .def_property(
            "check_derivative",
            [](gpr::InputParameters &self) { return self.check_derivative.value; },
            [](gpr::InputParameters &self, std::string val) { self.check_derivative.value = val; })
        .def_property(
            "report_level",
            [](gpr::InputParameters &self) { return self.report_level.value; },
            [](gpr::InputParameters &self, int val) { self.report_level.value = val; })
        .def_property(
            "max_iter",
            [](gpr::InputParameters &self) { return self.max_iter.value; },
            [](gpr::InputParameters &self, int val) { self.max_iter.value = val; })
        .def_property(
            "tolerance_func",
            [](gpr::InputParameters &self) { return self.tolerance_func.value; },
            [](gpr::InputParameters &self, double val) { self.tolerance_func.value = val; })
        .def_property(
            "tolerance_sol",
            [](gpr::InputParameters &self) { return self.tolerance_sol.value; },
            [](gpr::InputParameters &self, double val) { self.tolerance_sol.value = val; })
        .def_property(
            "lambda_limit",
            [](gpr::InputParameters &self) { return self.lambda_limit.value; },
            [](gpr::InputParameters &self, double val) { self.tolerance_sol.value = val; })
        .def_property(
            "lambda",
            [](gpr::InputParameters &self) { return self.lambda.value; },
            [](gpr::InputParameters &self, double val) { self.tolerance_sol.value = val; })
        .def("print", &gpr::InputParameters::print)
        .def("__repr__",
             [](gpr::InputParameters &self) { return fmt::format("<GPR InputParameters>");
             });

    py::class_<gpr::AtomsPositionAndType>(m, "AtomsPositionAndType")
        .def(py::init<>())
        .def_property(
            "positions",
            [](gpr::AtomsPositionAndType &self) { return self.positions.extractEigenMatrix(); },
            [](gpr::AtomsPositionAndType &self, Eigen::MatrixXd pos) {
                if (pos.cols() == 1) {
                    self.positions.resize(pos.cols(), pos.rows(), true);
                    self.positions.assignFromEigenMatrix(pos.transpose());
                } else if (pos.cols() > 1) {
                    self.positions.resize(pos.rows(), pos.cols(), true);
                    self.positions.assignFromEigenMatrix(pos);
                }
            })
        .def_property(
            "type",
            [](gpr::AtomsPositionAndType &self) { return self.type.extractEigenMatrix(); },
            [](gpr::AtomsPositionAndType &self, Eigen::MatrixXd typedata) {
                if (typedata.cols() == 1) {
                    self.type.resize(typedata.cols(), typedata.rows(), true);
                    self.type.assignFromEigenMatrix(typedata.cast<gpr::Index_t>().transpose());
                } else if (typedata.cols() > 1) {
                    self.type.resize(typedata.rows(), typedata.cols(), true);
                    self.type.assignFromEigenMatrix(typedata.cast<gpr::Index_t>());
                }
            })
        .def("__repr__", [](gpr::AtomsPositionAndType &self) {
            return fmt::format("positions:\n {}\n"
                               "typedata:\n {}\n"
                               "<GPR AtomsPositionAndType>",
                               self.positions.extractEigenMatrix(),
                               self.type.extractEigenMatrix());
        });

    py::class_<gpr::AtomsConfiguration>(m, "AtomsConfiguration")
        .def(py::init<>())
        .def_property(
            "positions",
            [](gpr::AtomsConfiguration &self) { return self.positions.extractEigenMatrix(); },
            [](gpr::AtomsConfiguration &self, Eigen::MatrixXd tmpinEig) {
                if (tmpinEig.cols() == 1) {
                    self.positions.resize(tmpinEig.cols(), tmpinEig.rows(), true);
                    self.positions.assignFromEigenMatrix(tmpinEig.transpose());
                } else if (tmpinEig.cols() > 1) {
                    self.positions.resize(tmpinEig.rows(), tmpinEig.cols(), true);
                    self.positions.assignFromEigenMatrix(tmpinEig);
                }
            })
        .def_property(
            "is_frozen",
            [](gpr::AtomsConfiguration &self) { return self.is_frozen.extractEigenMatrix(); },
            [](gpr::AtomsConfiguration &self, Eigen::MatrixXd tmpinEig) {
                if (tmpinEig.cols() == 1) {
                    self.is_frozen.resize(tmpinEig.cols(), tmpinEig.rows(), true);
                    self.is_frozen.assignFromEigenMatrix(tmpinEig.transpose().cast<uint8_t>());
                } else if (tmpinEig.cols() > 1) {
                    self.is_frozen.resize(tmpinEig.rows(), tmpinEig.cols(), true);
                    self.is_frozen.assignFromEigenMatrix(tmpinEig.cast<uint8_t>());
                }
            })
        .def_property(
            "id",
            [](gpr::AtomsConfiguration &self) { return self.id.extractEigenMatrix(); },
            [](gpr::AtomsConfiguration &self, Eigen::MatrixXd tmpinEig) {
                if (tmpinEig.cols() == 1) {
                    self.id.resize(tmpinEig.cols(), tmpinEig.rows(), true);
                    self.id.assignFromEigenMatrix(tmpinEig.transpose().cast<gpr::Index_t>());
                } else if (tmpinEig.cols() > 1) {
                    self.id.resize(tmpinEig.rows(), tmpinEig.cols(), true);
                    self.id.assignFromEigenMatrix(tmpinEig.cast<gpr::Index_t>());
                }
            })
        .def_property(
            "atomicNrs",
            [](gpr::AtomsConfiguration &self) { return self.atomicNrs.extractEigenMatrix(); },
            [](gpr::AtomsConfiguration &self, Eigen::MatrixXd tmpinEig) {
                if (tmpinEig.cols() == 1) {
                    self.atomicNrs.resize(tmpinEig.cols(), tmpinEig.rows(), true);
                    self.atomicNrs.assignFromEigenMatrix(tmpinEig.transpose().cast<int>());
                } else if (tmpinEig.cols() > 1) {
                    self.atomicNrs.resize(tmpinEig.rows(), tmpinEig.cols(), true);
                    self.atomicNrs.assignFromEigenMatrix(tmpinEig.cast<int>());
                }
            })
        .def_property(
            "type",
            [](gpr::AtomsConfiguration &self) { return self.type.extractEigenMatrix(); },
            [](gpr::AtomsConfiguration &self, Eigen::MatrixXd tmpinEig) {
                if (tmpinEig.cols() == 1) {
                    self.type.resize(tmpinEig.cols(), tmpinEig.rows(), true);
                    self.type.assignFromEigenMatrix(tmpinEig.transpose().cast<gpr::Index_t>());
                } else if (tmpinEig.cols() > 1) {
                    self.type.resize(tmpinEig.rows(), tmpinEig.cols(), true);
                    self.type.assignFromEigenMatrix(tmpinEig.cast<gpr::Index_t>());
                }
            })
        .def_property(
            "atoms_froz_active",
            [](gpr::AtomsConfiguration &self) { return self.atoms_froz_active; },
            [](gpr::AtomsConfiguration &self, gpr::AtomsPositionAndType inAtoms_froz_active) {
                self.atoms_froz_active = inAtoms_froz_active;
            })
        .def_property(
            "atoms_froz_inactive",
            [](gpr::AtomsConfiguration &self) { return self.atoms_froz_inactive; },
            [](gpr::AtomsConfiguration &self, gpr::AtomsPositionAndType inAtoms_froz_inactive) {
                self.atoms_froz_inactive = inAtoms_froz_inactive;
            })
        .def_property(
            "atoms_froz_inactive",
            [](gpr::AtomsConfiguration &self) { return self.atoms_froz_inactive; },
            [](gpr::AtomsConfiguration &self, gpr::AtomsPositionAndType inAtoms_froz_inactive) {
                self.atoms_froz_inactive = inAtoms_froz_inactive;
            })
        .def_property(
            "pairtype",
            [](gpr::AtomsConfiguration &self) { return self.pairtype.extractEigenMatrix(); },
            [](gpr::AtomsConfiguration &self, Eigen::MatrixXd tmpinEig) {
                if (tmpinEig.cols() == 1) {
                    self.pairtype.resize(tmpinEig.cols(), tmpinEig.rows(), true);
                    self.pairtype.assignFromEigenMatrix(tmpinEig.transpose().cast<int>());
                } else if (tmpinEig.cols() > 1) {
                    self.pairtype.resize(tmpinEig.rows(), tmpinEig.cols(), true);
                    self.pairtype.assignFromEigenMatrix(tmpinEig.cast<int>());
                }
            })
        .def_property(
            "n_pt",
            [](gpr::AtomsConfiguration &self) { return self.n_pt; },
            [](gpr::AtomsConfiguration &self, gpr::Index_t inn_pt) { self.n_pt = inn_pt; })
        .def("assignFromField", &gpr::AtomsConfiguration::assignFromField)
        .def("clear", &gpr::AtomsConfiguration::clear)
        .def("clearDistribution", &gpr::AtomsConfiguration::clearDistribution)
        .def("copy", &gpr::AtomsConfiguration::copy)
        .def("countMovingAtoms", &gpr::AtomsConfiguration::countMovingAtoms)
        .def("__repr__", [](gpr::AtomsConfiguration &self) {
            return fmt::format("<GPR AtomsConfiguration>");
        });

    py::class_<gpr::LBFGSInfo>(m, "LBFGSInfo")
        .def(py::init<>())
        .def_property(
            "deltaOrient",
            [](gpr::LBFGSInfo &self) { return self.deltaOrient.extractEigenMatrix(); },
            [](gpr::LBFGSInfo &self, Eigen::MatrixXd tmpinEig) {
                if (tmpinEig.cols() == 1) {
                    self.deltaOrient.resize(tmpinEig.cols(), tmpinEig.rows(), true);
                    self.deltaOrient.assignFromEigenMatrix(tmpinEig.transpose());
                } else if (tmpinEig.cols() > 1) {
                    self.deltaOrient.resize(tmpinEig.rows(), tmpinEig.cols(), true);
                    self.deltaOrient.assignFromEigenMatrix(tmpinEig);
                }
            })
        .def_property(
            "deltaF",
            [](gpr::LBFGSInfo &self) { return self.deltaF.extractEigenMatrix(); },
            [](gpr::LBFGSInfo &self, Eigen::MatrixXd tmpinEig) {
                if (tmpinEig.cols() == 1) {
                    self.deltaF.resize(tmpinEig.cols(), tmpinEig.rows(), true);
                    self.deltaF.assignFromEigenMatrix(tmpinEig.transpose());
                } else if (tmpinEig.cols() > 1) {
                    self.deltaF.resize(tmpinEig.rows(), tmpinEig.cols(), true);
                    self.deltaF.assignFromEigenMatrix(tmpinEig);
                }
            })
        .def_property(
            "F_old",
            [](gpr::LBFGSInfo &self) { return self.F_old.extractEigenMatrix(); },
            [](gpr::LBFGSInfo &self, Eigen::MatrixXd tmpinEig) {
                if (tmpinEig.cols() == 1) {
                    self.F_old.resize(tmpinEig.cols(), tmpinEig.rows(), true);
                    self.F_old.assignFromEigenMatrix(tmpinEig.transpose());
                } else if (tmpinEig.cols() > 1) {
                    self.F_old.resize(tmpinEig.rows(), tmpinEig.cols(), true);
                    self.F_old.assignFromEigenMatrix(tmpinEig);
                }
            })
        .def_property(
            "num_cg_iter",
            [](gpr::LBFGSInfo &self) { return self.num_cg_iter; },
            [](gpr::LBFGSInfo &self, gpr::Index_t num_cg_iter_val) {
                self.num_cg_iter = num_cg_iter_val;
            })
        .def_property(
            "num_lbfgs_iter",
            [](gpr::LBFGSInfo &self) { return self.num_lbfgs_iter; },
            [](gpr::LBFGSInfo &self, gpr::Index_t num_lbfgs_iter_val) {
                self.num_lbfgs_iter = num_lbfgs_iter_val;
            })
        .def("clear", &gpr::LBFGSInfo::clear)
        .def("__repr__", [](gpr::LBFGSInfo &self) {
            return fmt::format("CG_max: {}\n"
                               "LBFGS_max: {}\n"
                               "deltaOrient:\n {}\n"
                               "deltaF:\n {}\n"
                               "F_old:\n {}\n"
                               "<GPR LBFGSInfo>",
                               self.num_cg_iter,
                               self.num_lbfgs_iter,
                               self.deltaOrient.extractEigenMatrix(),
                               self.deltaF.extractEigenMatrix(),
                               self.F_old.extractEigenMatrix());
        });

    py::class_<gpr::TransitionParameters>(m, "TransitionParameters")
        .def(py::init<>())
        .def_readwrite("step_length", &gpr::TransitionParameters::step_length)
        .def_readwrite("max_step_length", &gpr::TransitionParameters::max_step_length)
        .def("__repr__", [](gpr::TransitionParameters &self) {
            return fmt::format("Step length: {}\n"
                               "Max step length: {}\n"
                               "<GPR TransitionParameters>",
                               self.step_length,
                               self.max_step_length);
        });

    py::class_<gpr::StopCriteriaForDimer>(m, "StopCriteriaForDimer")
        .def(py::init<>())
        .def_readwrite("force", &gpr::StopCriteriaForDimer::force)
        .def_readwrite("angle_rotation", &gpr::StopCriteriaForDimer::angle_rotation)
        .def("clear", &gpr::StopCriteriaForDimer::clear)
        .def("__repr__", [](gpr::StopCriteriaForDimer &self) {
            return fmt::format("Force: {}\n"
                               "Angle rotation: {}\n"
                               "<GPR StopCriteriaForDimer>",
                               self.force,
                               self.angle_rotation);
        });

    py::class_<gpr::Observation>(m, "Observation")
        .def(py::init<>())
        .def_property(
            "R",
            [](gpr::Observation &self) { return self.R.extractEigenMatrix(); },
            [](gpr::Observation &self, Eigen::MatrixXd tmpinEig) {
                if (tmpinEig.cols() == 1) {
                    self.R.resize(tmpinEig.cols(), tmpinEig.rows(), true);
                    self.R.assignFromEigenMatrix(tmpinEig.transpose());
                } else if (tmpinEig.cols() > 1) {
                    self.R.resize(tmpinEig.rows(), tmpinEig.cols(), true);
                    self.R.assignFromEigenMatrix(tmpinEig);
                }
            })
        .def_property(
            "E",
            [](gpr::Observation &self) { return self.E.extractEigenMatrix(); },
            [](gpr::Observation &self, Eigen::MatrixXd tmpinEig) {
                if (tmpinEig.cols() == 1) {
                    self.E.resize(tmpinEig.cols(), tmpinEig.rows(), true);
                    self.E.assignFromEigenMatrix(tmpinEig.transpose());
                } else if (tmpinEig.cols() > 1) {
                    self.E.resize(tmpinEig.rows(), tmpinEig.cols(), true);
                    self.E.assignFromEigenMatrix(tmpinEig);
                }
            })
        .def_property(
            "G",
            [](gpr::Observation &self) { return self.G.extractEigenMatrix(); },
            [](gpr::Observation &self, Eigen::MatrixXd tmpinEig) {
                if (tmpinEig.cols() == 1) {
                    self.G.resize(tmpinEig.cols(), tmpinEig.rows(), true);
                    self.G.assignFromEigenMatrix(tmpinEig.transpose());
                } else if (tmpinEig.cols() > 1) {
                    self.G.resize(tmpinEig.rows(), tmpinEig.cols(), true);
                    self.G.assignFromEigenMatrix(tmpinEig);
                }
            })
        .def("clear", &gpr::Observation::clear)
        .def("append", &gpr::Observation::append)         // TODO: Maybe buggy
        .def("printSizes", &gpr::Observation::printSizes) // TODO: Maybe buggy
        .def("__repr__", [](gpr::Observation &self) {
            return fmt::format("R:\n {}\n"
                               "E: {}\n"
                               "G:\n {}\n"
                               "<GPR Observation>",
                               self.R.extractEigenMatrix(),
                               self.E.extractEigenMatrix(),
                               self.G.extractEigenMatrix());
        });

}
