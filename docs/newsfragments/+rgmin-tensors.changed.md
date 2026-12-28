The fit, dimer and internal coordinate solvers borrow their buffers through
rgmin's C++ tensor handle. The rgmin subproject reports whether its build
includes HiGHS, so GPRidge no longer patches the dependency.
