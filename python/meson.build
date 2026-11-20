py = import('python').find_installation(pure: false)

nanobind_dep = dependency('nanobind')

py.extension_module(
    '_core',
    'gpr_optim/_core.cpp',
    gpr_sbom_digest_h,
    dependencies: [nanobind_dep, gpr_optim_dep, gpr_optim_deps],
    cpp_args: gpr_optim_args + ['-I' + meson.project_build_root()],
    install: true,
    subdir: 'gpr_optim',
    # libgpr_canonical_tiles sits next to _core in a wheel (meson.build).
    # The wheel ships the build-tree binary, so the origin must be in the
    # build RPATH; the build tree itself resolves through $ORIGIN/..
    build_rpath: gpr_wheel_origin,
    install_rpath: gpr_wheel_rpath,
    # No limited_api: nanobind 2.10's vectorcall macros need
    # PY_VECTORCALL_ARGUMENTS_OFFSET which is only in the full C API,
    # not the stable limited ABI <3.12. Build per-interpreter ABI.
)

py.install_sources(
    'gpr_optim/__init__.py',
    'gpr_optim/_api.py',
    'gpr_optim/_adapters.py',
    'gpr_optim/_calculator.py',
    'gpr_optim/_core.pyi',
    'gpr_optim/baker_board.py',
    'gpr_optim/ase_active_gp.py',
    'gpr_optim/ase_bridge.py',
    'gpr_optim/build_info.py',
    'gpr_optim/component_registry.py',
    'gpr_optim/engine.py',
    'gpr_optim/errors.py',
    'gpr_optim/_observers.py',
    'gpr_optim/_version.py',
    'gpr_optim/wheel_smoke.py',
    'gpr_optim/pyeon_bridge.py',
    'gpr_optim/policy.py',
    'gpr_optim/provenance.py',
    'gpr_optim/session.py',
    'gpr_optim/py.typed',
    'gpr_optim/surrogate.py',
    subdir: 'gpr_optim',
)

if sbom_enabled
    python_sbom_dir = py.get_install_dir() / 'gpr_optim' / 'sbom'
    custom_target(
        'python-package-sbom',
        input: [
            gpr_sbom_gen[0],
            gpr_sbom_gen[1],
            gpr_sbom_gen[2],
            gpr_sbom_gen[3],
        ],
        output: [
            'gpridge.cdx.json',
            'gpridge.spdx.json',
            'gpridge.spdx3.json',
            'gpridge.sbom.sha256',
        ],
        command: [
            find_program('python3'),
            '-c',
            'import shutil, sys; [shutil.copyfile(src, dst) for src, dst in zip(sys.argv[1:5], sys.argv[5:9])]',
            '@INPUT@',
            '@OUTPUT@',
        ],
        depends: gpr_sbom_gen,
        build_by_default: true,
        install: true,
        install_dir: [
            python_sbom_dir,
            python_sbom_dir,
            python_sbom_dir,
            python_sbom_dir,
        ],
        install_tag: 'runtime',
    )
endif

# New class-based API submodules: gp, neb, dimer.
py.install_sources(
    'gpr_optim/gp/__init__.py',
    'gpr_optim/gp/_model.py',
    subdir: 'gpr_optim/gp',
)
py.install_sources(
    'gpr_optim/neb/__init__.py',
    'gpr_optim/neb/_driver.py',
    'gpr_optim/neb/_local.py',
    subdir: 'gpr_optim/neb',
)
py.install_sources(
    'gpr_optim/dimer/__init__.py',
    'gpr_optim/dimer/_driver.py',
    subdir: 'gpr_optim/dimer',
)

py.install_sources(
    'gpr_optim/instanton/__init__.py',
    'gpr_optim/instanton/action_opt.py',
    'gpr_optim/instanton/cbe.py',
    'gpr_optim/instanton/circle_hess.py',
    'gpr_optim/instanton/cokriging.py',
    'gpr_optim/instanton/fdstep.py',
    'gpr_optim/instanton/gate.py',
    'gpr_optim/instanton/gfn2.py',
    'gpr_optim/instanton/manifold_ef.py',
    'gpr_optim/instanton/outer.py',
    'gpr_optim/instanton/solve.py',
    subdir: 'gpr_optim/instanton',
)
py.install_sources(
    'gpr_optim/instanton/bead/__init__.py',
    'gpr_optim/instanton/bead/banded.py',
    'gpr_optim/instanton/bead/continuation.py',
    'gpr_optim/instanton/bead/ring.py',
    subdir: 'gpr_optim/instanton/bead',
)
py.install_sources(
    'gpr_optim/instanton/spectral/__init__.py',
    'gpr_optim/instanton/spectral/cc_galerkin.py',
    'gpr_optim/instanton/spectral/hill.py',
    'gpr_optim/instanton/spectral/median.py',
    'gpr_optim/instanton/spectral/quadrature.py',
    'gpr_optim/instanton/spectral/spectral.py',
    subdir: 'gpr_optim/instanton/spectral',
)

# Engine adapters import optional packages only when constructed.
py.install_sources(
    'gpr_optim/integrations/__init__.py',
    'gpr_optim/integrations/ase_oracle.py',
    'gpr_optim/integrations/errors.py',
    'gpr_optim/integrations/geometry.py',
    'gpr_optim/integrations/gromacs_quantities.py',
    'gpr_optim/integrations/lammps_oracle.py',
    'gpr_optim/integrations/openmm_oracle.py',
    'gpr_optim/integrations/oracle.py',
    'gpr_optim/integrations/plumed_bias.py',
    'gpr_optim/integrations/units.py',
    subdir: 'gpr_optim/integrations',
)

py.install_sources(
    'gpr_optim/integrations/examples/__init__.py',
    'gpr_optim/integrations/examples/harmonic_oracle.py',
    subdir: 'gpr_optim/integrations/examples',
)
