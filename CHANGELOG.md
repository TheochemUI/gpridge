# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project uses [towncrier](https://towncrier.readthedocs.io/) for
changelog management.

<!-- towncrier release notes start -->

## [0.2.0](https://github.com/theochemui/gpr_optim/tree/0.2.0) - 2026-03-17

### Removed

- Remove legacy CMakeLists.txt, Makefile, and .gitlab-ci.yml; Meson is now the sole build system

### Added

- Add Coq formal proofs for SE kernel properties (symmetry, non-negativity, value bounds)
- Add `gpr::linalg` backend abstraction layer with Eigen, Kokkos, cuSOLVER, and stdpar backends selectable via `-Dlinalg_backend=`
- Add optional Google Highway SIMD acceleration for distance kernel hot path (1.4-1.7x speedup with frozen atoms)
- Enable nanobind stable ABI (limited_api=3.12) producing version-independent abi3 wheels for Python 3.12+
- Expose `GaussianProcessRegression` to Python with `default_gpr_parameters()` for standalone GP training and prediction
- Implement the earth mover's distance
- Remove overall rotations
- Use Capn'Proto for the parameters

### Developer

- Add Google Benchmark micro-benchmarks for dist_at() and SexpatCF covariance construction
- Add SymPy symbolic validation tests for GP kernel math and end-to-end nanobind pipeline

### Changed

- Bump minimum Python to 3.12; drop 3.9/3.10/3.11 support
- Convert owning raw pointers to std::unique_ptr in GaussianProcessRegression and AtomicDimer
- Replace standalone doxyYoda Doxygen site with integrated Sphinx/Shibuya documentation using doxyrest for C++ API reference
- Vectorize Eigen operations, pre-compute loop-invariant quantities, reduce heap allocations, and use block copies across the GP hot-path (Distance, Gradient, ADAM, ConstantCF, LikGaussian, GaussianProcessRegression). Benchmarks show 25% faster SCG dimer and 23% faster ADAM dimer vs main.
