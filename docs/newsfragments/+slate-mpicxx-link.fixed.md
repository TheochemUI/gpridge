`-Dlinalg_backend=slate` and `-Dlinalg_backend=scalapack` link against Open MPI without its C++ bindings.
The bindings that `mpi.h` declares left undefined `MPI::Comm` symbols.
