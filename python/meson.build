# py and nb_* are resolved in the top-level meson.build before SBOM generation.
nb_combined = custom_target(
    'nanobind_combined_cpp',
    output: 'nb_combined.cpp',
    command: [
        py,
        '-c',
        'import shutil, sys; shutil.copyfile(sys.argv[1], sys.argv[2])',
        nb_source,
        '@OUTPUT@',
    ],
)
nb_compile = [
    '-I' + nb_include,
    '-I' + nb_robin,
    # nb_combined.cpp includes its sibling .cpp files by quoted name.
    '-I' + nb_srcdir,
    '-fno-strict-aliasing',
    '-DGPR_NANOBIND_VERSION="' + nb_version + '"',
    '-DGPR_NANOBIND_HEADER_SHA256="' + nb_header_sha + '"',
]
nb_link = []
if meson.get_compiler('cpp').get_argument_syntax() == 'msvc'
    nb_compile += ['/D_CRT_SECURE_NO_WARNINGS']
endif
# _core has shared mutable state and must retain the GIL on every CPython
# build. In particular, do not request nanobind's free-threaded module mode:
# it makes the extension advertise Py_MOD_GIL_NOT_USED on free-threaded
# CPython.
if not get_option('debug')
    nb_compile += ['-DNB_COMPACT_ASSERTIONS']
    nb_link += ['-Wl,-s']
endif
if host_machine.system() == 'darwin'
    soabi = py.get_variable('SOABI')
    sym = soabi.startswith('cp') ? 'darwin-ld-cpython.sym' : 'darwin-ld-pypy.sym'
    nb_link += ['-Wl,@' + nb_cmake / sym]
elif host_machine.system() != 'windows'
    nb_compile += ['-ffunction-sections', '-fdata-sections']
    nb_link += ['-Wl,--gc-sections']
endif
nanobind_dep = declare_dependency(
    sources: nb_combined,
    compile_args: nb_compile,
    link_args: nb_link,
    dependencies: py.dependency(),
)

# A prefix install puts _core in platlib/gpridge and the shared libraries
# in libdir. The project link arguments are the path from bindir to libdir,
# which does not reach libdir from that package directory. install_rpath is
# $ORIGIN (@loader_path on macOS) plus the relative path between those two
# directories, both taken against prefix. A wheel keeps gpr_wheel_rpath.
_core_origin = host_machine.system() == 'darwin' ? '@loader_path' : '$ORIGIN'
if gpr_wheel_libs
    gpr_core_install_rpath = gpr_wheel_rpath
else
    _py_core = py.get_install_dir() / 'gpridge'
    _py_abs = fs.is_absolute(_py_core) ? _py_core : get_option('prefix') / _py_core
    _lib_opt = get_option('libdir')
    _lib_abs = fs.is_absolute(_lib_opt) ? _lib_opt : get_option('prefix') / _lib_opt
    _rel_lib = fs.relative_to(_lib_abs, _py_abs)
    if fs.is_absolute(_rel_lib)
        error(
            'libdir is not a relative path from the installed gpridge package',
        )
    endif
    if _rel_lib == '.' or _rel_lib == ''
        gpr_core_install_rpath = _core_origin
    else
        gpr_core_install_rpath = _core_origin + ':' + (_core_origin / _rel_lib)
    endif
endif

gpr_py_core = py.extension_module(
    '_core',
    'gpridge/_core.cpp',
    gpr_sbom_digest_h,
    dependencies: [nanobind_dep, gpridge_dep, gpridge_deps],
    cpp_args: gpridge_args + ['-I' + meson.project_build_root()],
    install: true,
    subdir: 'gpridge',
    # libgpr_canonical_tiles sits next to _core in a wheel (meson.build).
    # The wheel ships the build-tree binary, so the origin must be in the
    # build RPATH; the build tree itself resolves through $ORIGIN/..
    # The prefix install_rpath above does not include the build directory.
    build_rpath: gpr_wheel_origin,
    install_rpath: gpr_core_install_rpath,
    # No limited_api: nanobind 2.10's vectorcall macros need
    # PY_VECTORCALL_ARGUMENTS_OFFSET which is only in the full C API,
    # not the stable limited ABI <3.12. Build per-interpreter ABI.
)

py.install_sources(
    'gpridge/__init__.py',
    'gpridge/_api.py',
    'gpridge/_adapters.py',
    'gpridge/_calculator.py',
    'gpridge/_core.pyi',
    'gpridge/baker_board.py',
    'gpridge/ase_active_gp.py',
    'gpridge/ase_bridge.py',
    'gpridge/build_info.py',
    'gpridge/engine.py',
    'gpridge/errors.py',
    'gpridge/fes.py',
    'gpridge/_observers.py',
    'gpridge/_version.py',
    'gpridge/wheel_smoke.py',
    'gpridge/pyeon_bridge.py',
    'gpridge/policy.py',
    'gpridge/provenance.py',
    'gpridge/session.py',
    'gpridge/py.typed',
    'gpridge/surrogate.py',
    subdir: 'gpridge',
)

if sbom_enabled
    python_sbom_dir = py.get_install_dir() / 'gpridge' / 'sbom'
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
    'gpridge/gp/__init__.py',
    'gpridge/gp/_model.py',
    subdir: 'gpridge/gp',
)
py.install_sources(
    'gpridge/neb/__init__.py',
    'gpridge/neb/_driver.py',
    'gpridge/neb/_local.py',
    subdir: 'gpridge/neb',
)
py.install_sources(
    'gpridge/dimer/__init__.py',
    'gpridge/dimer/_driver.py',
    subdir: 'gpridge/dimer',
)

py.install_sources(
    'gpridge/instanton/__init__.py',
    'gpridge/instanton/action_opt.py',
    'gpridge/instanton/cbe.py',
    'gpridge/instanton/circle_hess.py',
    'gpridge/instanton/cokriging.py',
    'gpridge/instanton/fdstep.py',
    'gpridge/instanton/gate.py',
    'gpridge/instanton/gfn2.py',
    'gpridge/instanton/manifold_ef.py',
    'gpridge/instanton/outer.py',
    'gpridge/instanton/solve.py',
    subdir: 'gpridge/instanton',
)
py.install_sources(
    'gpridge/instanton/bead/__init__.py',
    'gpridge/instanton/bead/banded.py',
    'gpridge/instanton/bead/continuation.py',
    'gpridge/instanton/bead/ring.py',
    subdir: 'gpridge/instanton/bead',
)
py.install_sources(
    'gpridge/instanton/spectral/__init__.py',
    'gpridge/instanton/spectral/cc_galerkin.py',
    'gpridge/instanton/spectral/hill.py',
    'gpridge/instanton/spectral/quadrature.py',
    'gpridge/instanton/spectral/spectral.py',
    subdir: 'gpridge/instanton/spectral',
)

# Engine adapters import optional packages only when constructed.
py.install_sources(
    'gpridge/integrations/__init__.py',
    'gpridge/integrations/ase_oracle.py',
    'gpridge/integrations/errors.py',
    'gpridge/integrations/geometry.py',
    'gpridge/integrations/gromacs_quantities.py',
    'gpridge/integrations/lammps_oracle.py',
    'gpridge/integrations/openmm_oracle.py',
    'gpridge/integrations/oracle.py',
    'gpridge/integrations/plumed_bias.py',
    'gpridge/integrations/units.py',
    subdir: 'gpridge/integrations',
)

py.install_sources(
    'gpridge/integrations/examples/__init__.py',
    'gpridge/integrations/examples/harmonic_oracle.py',
    subdir: 'gpridge/integrations/examples',
)
