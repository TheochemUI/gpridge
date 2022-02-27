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
}
