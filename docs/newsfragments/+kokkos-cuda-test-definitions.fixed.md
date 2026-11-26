The CUDA tests and the molecular benchmark of a Kokkos build compile again. They include `KokkosBackend.h`, which needs the execution and memory kinds from the build, and only the library target passed them to the CUDA compiler.
The CUDA build of `bench_molecular_posterior` no longer hands the host `-march` argument to the CUDA compiler.
The shared library of a CUDA build contains the Kokkos environment assembly, which only its test calls and a plain static link left out.
