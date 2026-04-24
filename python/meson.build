py = import('python').find_installation(pure: false)

nanobind_dep = dependency('nanobind')

py.extension_module(
    '_core',
    'gpr_optim/_core.cpp',
    dependencies: [nanobind_dep, gpr_optim_dep, gpr_optim_deps],
    cpp_args: gpr_optim_args,
    install: true,
    subdir: 'gpr_optim',
    limited_api: '3.12',
)

py.install_sources(
    'gpr_optim/__init__.py',
    'gpr_optim/_api.py',
    'gpr_optim/_adapters.py',
    'gpr_optim/_calculator.py',
    subdir: 'gpr_optim',
)
