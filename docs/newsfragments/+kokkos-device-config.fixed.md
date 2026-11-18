Kokkos device selection reads the installed CMake device and vendor BLAS metadata. CUDA dependencies stay on the device translation units, while GP callers compile with the host C++ compiler.
