project(
    'gpr_core_math',
    'c',
    license: 'MIT',
    default_options: ['c_std=gnu11', 'optimization=3', 'warning_level=0'],
)

# Explicit FMA calls belong to the evaluation's error bounds; implicit
# contraction and reassociation must not change those operations.
core_math_args = [
    '-ffp-contract=off', '-fno-fast-math', '-frounding-math', '-fno-math-errno',
    '-Dcr_exp=gpr_core_exp', '-Dcr_log=gpr_core_log',
    '-Dcr_lgamma=gpr_core_lgamma',
]
cc = meson.get_compiler('c')
if cc.has_argument('-mfma')
    core_math_args += ['-mfma']
endif
core_math_lib = static_library(
    'gpr_core_math',
    files('src/binary64/exp/exp.c', 'src/binary64/log/log.c', 'PrivateLgamma.c'),
    include_directories: include_directories('.'),
    c_args: core_math_args,
    gnu_symbol_visibility: 'hidden',
    pic: true,
    install: false,
)
