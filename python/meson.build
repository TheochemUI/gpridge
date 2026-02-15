py = import('python').find_installation(pure: false)

nanobind_dep = dependency('nanobind')

py.extension_module(
    '_core',
    'gpr_optim/_core.cpp',
    dependencies: [nanobind_dep, libgprd_dep, gprd_deps],
    cpp_args: gprd_args,
    install: true,
    subdir: 'gpr_optim',
)

py.install_sources(
    'gpr_optim/__init__.py',
    subdir: 'gpr_optim',
)
