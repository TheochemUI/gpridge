`easybuild/generate_easyconfig.py --backend kokkos` renders a recipe for
the portable Kokkos backend against the `Kokkos` and `Kokkos-Kernels`
5.1.1 modules of `foss/2026.1`. `--cuda 13.3.0` selects their device
installation and writes the Meson native file for `nvcc`.
