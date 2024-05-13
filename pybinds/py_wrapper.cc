#include "py_wrapper.hpp"

PYBIND11_MODULE(pyegpr, m) {
    py_vector3_reg(m);
    py_field(m);
    py_coord(m);
    py_structures(m);
    py_managers(m);
    py_eampotential(m);
    py_priorbase(m);
    py_priors(m);
    py_likgaussian(m);
    py_sexpatcf(m);
    py_constantcf(m);
    py_distance(m);
    py_gradient(m);
    py_dimer(m);
    py_lbfgs(m);
    py_scg(m);
    py_gaussianprocessregression(m);
    py_atomicdimer(m);
    py_problemsetup(m);
}
