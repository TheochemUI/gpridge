`easybuild/generate_easyconfig.py --backend kokkos` renders a recipe for
the portable Kokkos backend against the `Kokkos` and `Kokkos-Kernels`
5.1.1 modules of `foss/2026.1`. `--cuda 13.3.0` selects their device
installation and writes the Meson native file for `nvcc`.
`easybuild/kokkos_pic.py` derives the position-independent Kokkos
easyconfigs that recipe depends on. The ScaLAPACK and Kokkos device
recipes accept `RUNPATH` in EasyBuild's sanity check.
The device recipe stops before configuring when the Kokkos module has no
CUDA device, which is what the stock easyconfig installs on EESSI.
`kokkos_pic.py --cuda-arch` derives a Kokkos easyconfig that enables the
backend for a named GPU architecture.
