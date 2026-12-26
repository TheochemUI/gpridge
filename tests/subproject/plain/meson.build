# A project that has nothing but gpridge. run.sh asks what it installs.
project(
    'gpridge-plain-parent',
    'c',
    'cpp',
    version: '0.1.0',
    default_options: ['cpp_std=c++20', 'buildtype=release'],
    meson_version: '>=1.8.0',
)
subproject('gpridge', default_options: ['use_hdf5=false'])
