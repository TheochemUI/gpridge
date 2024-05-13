#include "py_wrapper.hpp"

PYBIND11_MODULE(pyegpr, m) {
    py_vector3_reg(m);
}
